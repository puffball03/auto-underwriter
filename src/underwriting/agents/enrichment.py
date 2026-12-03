"""Enrichment agent: parallel lookups that retry independently, then a deterministic discrepancy.

Each MVR, claims and VIN lookup runs on its own thread inside its own ``with_retry``, so one
failing source never repeats the others. Claims failing for good is survivable
(``CLAIMS_UNAVAILABLE``); MVR or VIN failing for good raises ``AgentFailed``, because points and
the vehicle depend on them. Haiku only maps free-text descriptions onto canonical event types;
the discrepancy is the domain's set difference, so the same records always give the same answer.

This agent owns its retries; the node must call it directly, not through another ``with_retry``.
"""

import contextvars
import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from pydantic import Field, ValidationError
from pydantic_core import InitErrorDetails

from underwriting.domain.discrepancy import find_discrepancies
from underwriting.domain.models import (
    Applicant,
    ClaimRecord,
    ClaimsHistory,
    DomainModel,
    DriverHistory,
    DrivingEvent,
    EnrichmentResult,
    EventType,
    MVRRecord,
    Source,
    VehicleRecord,
)
from underwriting.domain.reason_codes import Agent, ReasonCode
from underwriting.ports.enrichment import ClaimsService, MVRService, NotFound, VINService
from underwriting.ports.llm import LLMClient, Message
from underwriting.reliability.errors import AgentFailed
from underwriting.reliability.retry import Attempt, CaseBudget, RetryPolicy, with_retry

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "prompts"
PROMPT_VERSION = "enrichment_v1"
PROMPT_FILE = PROMPTS_DIR / f"{PROMPT_VERSION}.md"
ENRICHMENT_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class EnrichmentPorts:
    mvr: MVRService
    claims: ClaimsService
    vin: VINService


# ---------- the LLM's output schema ----------
class MappedDescription(DomainModel):
    description: str
    event_type: EventType


class EventMapping(DomainModel):
    items: list[MappedDescription] = Field(default_factory=list)


class EnrichmentOutput(DomainModel):
    enrichment: EnrichmentResult
    histories: list[DriverHistory] = Field(default_factory=list)  # drivers whose MVR was found
    discrepancies: list[DrivingEvent] = Field(default_factory=list)
    reason_codes: list[ReasonCode] = Field(default_factory=list)


@dataclass(frozen=True)
class _Retry:
    budget: CaseBudget
    sleeper: Callable[[float], None]
    policy: RetryPolicy

    def run[T](self, fn: Callable[[Attempt], T]) -> T:
        return with_retry(
            fn, agent=Agent.ENRICHMENT, budget=self.budget, sleeper=self.sleeper, policy=self.policy
        )


def _submit[T](executor: Executor, fn: Callable[[], T]) -> Future[T]:
    # Each task runs in a copy of the caller's context, so trace spans opened inside a lookup
    # thread keep the enrichment span as their parent, whatever executor is injected.
    return executor.submit(contextvars.copy_context().run, fn)


@dataclass(frozen=True)
class _Lookups:
    mvr: list[MVRRecord | NotFound]  # one per driver, in application order
    claims: list[ClaimsHistory | NotFound | None]  # None: claims unavailable after retries
    vehicle: VehicleRecord | NotFound


def _run_lookups(
    applicant: Applicant, ports: EnrichmentPorts, retry: _Retry, executor: Executor
) -> _Lookups:
    licenses = [driver.license_number for driver in applicant.drivers]
    mvr_futures = [
        _submit(executor, lambda key=key: retry.run(lambda _: ports.mvr.lookup(key)))
        for key in licenses
    ]
    claims_futures = [
        _submit(executor, lambda key=key: retry.run(lambda _: ports.claims.lookup(key)))
        for key in licenses
    ]
    vin = applicant.vehicle.vin
    vin_future = _submit(executor, lambda: retry.run(lambda _: ports.vin.lookup(vin)))

    claims: list[ClaimsHistory | NotFound | None] = []
    for future in claims_futures:
        try:
            claims.append(future.result())
        except AgentFailed:
            claims.append(None)  # survivable: continue with CLAIMS_UNAVAILABLE
    # MVR and VIN failures propagate: points and the vehicle depend on them.
    return _Lookups(
        mvr=[future.result() for future in mvr_futures],
        claims=claims,
        vehicle=vin_future.result(),
    )


def _descriptions(applicant: Applicant, lookups: _Lookups) -> list[str]:
    found_mvr = [record for record in lookups.mvr if isinstance(record, MVRRecord)]
    found_claims = [history for history in lookups.claims if isinstance(history, ClaimsHistory)]
    texts = (
        [event.description for record in found_mvr for event in record.events]
        + [claim.description for history in found_claims for claim in history.claims]
        + [d.description for driver in applicant.drivers for d in driver.disclosures]
    )
    return list(dict.fromkeys(texts))  # each description once, first-seen order


def _messages(descriptions: Sequence[str], attempt: Attempt) -> list[Message]:
    messages = [
        Message(role="system", content=PROMPT_FILE.read_text().strip()),
        Message(role="user", content=json.dumps({"descriptions": list(descriptions)}, indent=2)),
    ]
    if attempt.repair_of is not None:
        messages.append(
            Message(
                role="user",
                content=(
                    f"Your previous answer failed validation:\n{attempt.repair_of}\n"
                    "Map every description in the list exactly once."
                ),
            )
        )
    return messages


def _map_descriptions(
    descriptions: Sequence[str], llm: LLMClient, retry: _Retry
) -> dict[str, EventType]:
    def call(attempt: Attempt) -> dict[str, EventType]:
        mapping = llm.complete(
            role="extraction",
            messages=_messages(descriptions, attempt),
            schema=EventMapping,
            timeout_s=ENRICHMENT_TIMEOUT_S,
            prompt_version=PROMPT_VERSION,
        ).parsed
        table = {item.description: item.event_type for item in mapping.items}
        unmapped = [text for text in descriptions if text not in table]
        if unmapped:
            # A schema-shaped failure, so with_retry gives it the one repair attempt.
            errors: list[InitErrorDetails] = [
                {"type": "missing", "loc": ("items", text), "input": None} for text in unmapped
            ]
            raise ValidationError.from_exception_data("EventMapping", errors)
        return table

    return retry.run(call)


def _history(
    license_number: str,
    mvr: MVRRecord,
    claims: ClaimsHistory | NotFound | None,
    disclosures: Sequence[tuple[date, str]],
    table: dict[str, EventType],
) -> DriverHistory:
    claim_records: list[ClaimRecord] = claims.claims if isinstance(claims, ClaimsHistory) else []
    records = [
        DrivingEvent(event_date=event.event_date, event_type=table[event.description])
        for event in mvr.events
    ] + [
        DrivingEvent(event_date=claim.claim_date, event_type=table[claim.description])
        for claim in claim_records
    ]
    return DriverHistory(
        license_number=license_number,
        license_status=mvr.license_status,
        records=records,
        disclosures=[
            DrivingEvent(event_date=day, event_type=table[text]) for day, text in disclosures
        ],
    )


def enrichment_agent(
    applicant: Applicant,
    *,
    application_date: date,
    lookback_months: int,
    ports: EnrichmentPorts,
    llm: LLMClient,
    budget: CaseBudget,
    sleeper: Callable[[float], None] = time.sleep,
    policy: RetryPolicy = RetryPolicy(),  # noqa: B008 - frozen, so sharing the default is safe
    executor: Executor | None = None,
) -> EnrichmentOutput:
    retry = _Retry(budget=budget, sleeper=sleeper, policy=policy)
    if executor is None:
        with ThreadPoolExecutor(max_workers=2 * len(applicant.drivers) + 1) as own_executor:
            lookups = _run_lookups(applicant, ports, retry, own_executor)
    else:
        lookups = _run_lookups(applicant, ports, retry, executor)

    descriptions = _descriptions(applicant, lookups)
    table = _map_descriptions(descriptions, llm, retry) if descriptions else {}

    histories: list[DriverHistory] = []
    discrepancies: list[DrivingEvent] = []
    for driver, mvr, claims in zip(applicant.drivers, lookups.mvr, lookups.claims, strict=True):
        if not isinstance(mvr, MVRRecord):
            continue  # MVR not found: no history to assess (reported below)
        history = _history(
            driver.license_number,
            mvr,
            claims,
            [(d.event_date, d.description) for d in driver.disclosures],
            table,
        )
        histories.append(history)
        discrepancies += find_discrepancies(
            records=history.records,
            disclosures=history.disclosures,
            application_date=application_date,
            lookback_months=lookback_months,
        )

    not_found = {Source.MVR for record in lookups.mvr if isinstance(record, NotFound)}
    not_found |= {Source.CLAIMS for history in lookups.claims if isinstance(history, NotFound)}
    if isinstance(lookups.vehicle, NotFound):
        not_found.add(Source.VIN)
    unavailable = {Source.CLAIMS} if None in lookups.claims else set[Source]()

    reason_codes: list[ReasonCode] = []
    if Source.MVR in not_found:
        reason_codes.append(ReasonCode.MVR_NOT_FOUND)
    if Source.VIN in not_found:
        reason_codes.append(ReasonCode.VIN_NOT_FOUND)
    if unavailable:
        reason_codes.append(ReasonCode.CLAIMS_UNAVAILABLE)
    if discrepancies:
        reason_codes.append(ReasonCode.MATERIAL_DISCREPANCY)

    return EnrichmentOutput(
        enrichment=EnrichmentResult(
            mvr=[record for record in lookups.mvr if isinstance(record, MVRRecord)],
            claims=[
                claim
                for history in lookups.claims
                if isinstance(history, ClaimsHistory)
                for claim in history.claims
            ],
            vehicle=lookups.vehicle if isinstance(lookups.vehicle, VehicleRecord) else None,
            not_found=frozenset(not_found),
            unavailable=frozenset(unavailable),
        ),
        histories=histories,
        discrepancies=discrepancies,
        reason_codes=reason_codes,
    )
