"""Offline LLM: a deterministic, rule-based stand-in so the CLI runs without Foundry keys.

It answers the same messages the real agents send, picked by the requested schema:

- intake: normalizes the JSON form in the user message the way the intake prompt asks Haiku to;
- enrichment: maps each description to an event type by NJ statute number and keywords;
- risk scoring: keeps the deterministic base score (no adjustment);
- recommendation: a plain template rationale naming the decided outcome and reason codes.

It is a demo and CI adapter, not a model: it never invents a value the form does not contain,
and anything it cannot read is returned as null for the agents' own checks to report.
"""

import json
import re
from datetime import date, datetime
from typing import Any, cast

from pydantic import BaseModel

from underwriting.agents.enrichment import EventMapping, MappedDescription
from underwriting.agents.intake import ExtractedDriver, IntakeExtraction
from underwriting.agents.recommendation import RationaleDraft
from underwriting.agents.risk_scoring import AdjustmentDraft
from underwriting.domain.models import DisclosedEvent, EventType, Ownership, PrimaryUse
from underwriting.ports.llm import LLMResult, LLMRole, Message

OFFLINE_MODEL = "offline"

_STATUTE = re.compile(r"\d+:\d+-\d+")  # e.g. 39:4-98, removed before reading mph figures

# First match wins; more specific phrases come before the general ones they contain.
_KEYWORDS: list[tuple[EventType, tuple[str, ...]]] = [
    (EventType.DUI, ("39:4-50", "intoxicated", "dui", "dwi", "under the influence")),
    (EventType.RECKLESS_DRIVING, ("39:4-96", "reckless")),
    (EventType.CARELESS_DRIVING, ("39:4-97", "careless")),
    (EventType.FAILURE_TO_YIELD, ("yield",)),
    (EventType.IMPROPER_PASSING, ("passing",)),
    (EventType.COMPREHENSIVE_CLAIM, ("hail", "theft", "stolen", "fire", "vandal", "flood")),
    (EventType.NON_AT_FAULT_ACCIDENT, ("not at fault", "while parked", "hit by")),
    (EventType.AT_FAULT_ACCIDENT, ("at fault", "my fault", "rear-ended", "accident", "collision")),
]


def _first_user_payload(messages: list[Message]) -> dict[str, Any]:
    for message in messages:
        if message.role == "user":
            try:
                payload = json.loads(message.content)
            except json.JSONDecodeError:
                return {}
            return payload if isinstance(payload, dict) else {}
    return {}


# ---------- intake ----------
def _date(text: object) -> date | None:
    if not isinstance(text, str) or not text.strip():
        return None
    for layout in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text.strip(), layout).date()
        except ValueError:
            continue
    return None


def _number(text: object) -> int | None:
    digits = re.sub(r"\D", "", text) if isinstance(text, str) else ""
    return int(digits) if digits else None


def _text(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _primary_use(text: object) -> PrimaryUse | None:
    lowered = text.lower() if isinstance(text, str) else ""
    if not lowered.strip():
        return None
    if "commut" in lowered:
        return PrimaryUse.COMMUTE  # mixed use with any commuting is commute
    if "business" in lowered:
        return PrimaryUse.BUSINESS
    return PrimaryUse.PLEASURE


def _ownership(text: object) -> Ownership | None:
    lowered = text.strip().lower() if isinstance(text, str) else ""
    return Ownership(lowered) if lowered in Ownership._value2member_map_ else None


def _driver(raw: dict[str, Any]) -> ExtractedDriver:
    disclosures = raw.get("disclosures")
    return ExtractedDriver(
        full_name=_text(raw.get("full_name")),
        date_of_birth=_date(raw.get("date_of_birth")),
        license_number=_text(raw.get("license_number")),
        year_first_licensed=_number(raw.get("first_licensed")),
        disclosures=(
            None
            if disclosures is None
            else [
                DisclosedEvent(event_date=day, description=str(item.get("description", "")))
                for item in disclosures
                if (day := _date(item.get("date"))) is not None and item.get("description")
            ]
        ),
    )


def _intake(payload: dict[str, Any]) -> IntakeExtraction:
    form: dict[str, Any] = payload.get("form") or {}
    devices = _text(form.get("anti_theft_devices"))
    return IntakeExtraction(
        drivers=[_driver(driver) for driver in form.get("drivers") or []],
        street=_text(form.get("street")),
        city=_text(form.get("city")),
        state=_text(form.get("state")),
        garaging_zip=_text(form.get("zip")),
        vin=_text(form.get("vin")),
        annual_mileage=_number(form.get("annual_mileage")),
        primary_use=_primary_use(form.get("primary_use")),
        ownership=_ownership(form.get("ownership")),
        anti_theft_devices=[part.strip() for part in devices.split(",")] if devices else None,
        phone=_text(form.get("phone")),
        email=_text(form.get("email")),
    )


# ---------- enrichment ----------
def map_description(description: str) -> EventType:
    lowered = description.lower()
    if "speed" in lowered:
        figures = [int(n) for n in re.findall(r"\d+", _STATUTE.sub(" ", lowered))]
        return (
            EventType.SPEEDING_15_PLUS
            if figures and max(figures) >= 15
            else (EventType.SPEEDING_1_TO_14)
        )
    for event_type, keywords in _KEYWORDS:
        if any(keyword in lowered for keyword in keywords):
            return event_type
    # Unrecognized: a 2-point moving violation, so an unknown entry is never silently free.
    return EventType.CARELESS_DRIVING


def _mapping(payload: dict[str, Any]) -> EventMapping:
    descriptions = [str(text) for text in payload.get("descriptions") or []]
    return EventMapping(
        items=[
            MappedDescription(description=text, event_type=map_description(text))
            for text in descriptions
        ]
    )


# ---------- risk scoring and recommendation ----------
def _adjustment() -> AdjustmentDraft:
    return AdjustmentDraft(
        adjustment=0.0,
        factor="points",
        rationale="Offline mode: the deterministic base score is used unchanged.",
    )


def _rationale(payload: dict[str, Any]) -> RationaleDraft:
    outcome = str(payload.get("outcome") or "unknown")
    codes = [str(code) for code in payload.get("reason_codes") or []]
    because = f" because of {', '.join(codes)}" if codes else ""
    return RationaleDraft(
        rationale=f"Offline mode: the underwriting rules decided {outcome}{because}.",
        reviewer_summary=(
            "Offline mode: work through the checklist items below." if outcome == "refer" else None
        ),
    )


class OfflineLLMClient:
    def complete[T: BaseModel](
        self,
        *,
        role: LLMRole,
        messages: list[Message],
        schema: type[T],
        timeout_s: float,
        prompt_version: str | None = None,
    ) -> LLMResult[T]:
        payload = _first_user_payload(messages)
        answer: BaseModel
        if schema is IntakeExtraction:
            answer = _intake(payload)
        elif schema is EventMapping:
            answer = _mapping(payload)
        elif schema is AdjustmentDraft:
            answer = _adjustment()
        elif schema is RationaleDraft:
            answer = _rationale(payload)
        else:
            raise ValueError(f"OfflineLLMClient cannot answer {schema.__name__}")
        return LLMResult[T](
            parsed=cast(T, answer),
            model=OFFLINE_MODEL,
            tokens_in=0,
            tokens_out=0,
            latency_ms=0.0,
        )
