"""The fixture world for graph tests: the nine applications, their records, and stub models.

``CANONICAL_EVENTS`` stands in for the enrichment LLM (every fixture description mapped to its
event type), and ``extraction`` stands in for a well-behaved intake LLM: it normalizes a raw
fixture form the way the prompt asks Haiku to. The data guards and the graph tests share both,
so a fixture change updates every consumer at once.
"""

import re
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

from tests.fakes.clock import FakeClock, FakeSleeper
from tests.fakes.llm import SchemaStubLLMClient
from underwriting.adapters.fault_injection import FaultPlan, parse_faults
from underwriting.adapters.fixture_enrichment import FixtureEnrichmentService
from underwriting.agents.enrichment import EnrichmentPorts, EventMapping, MappedDescription
from underwriting.agents.intake import ExtractedDriver, IntakeExtraction
from underwriting.agents.recommendation import RationaleDraft
from underwriting.agents.risk_scoring import AdjustmentDraft
from underwriting.domain.models import (
    DisclosedEvent,
    EventType,
    Ownership,
    PrimaryUse,
    RawApplication,
    RawDriver,
)
from underwriting.domain.points import load_points_schedule
from underwriting.domain.scoring import load_tier_config
from underwriting.graph.nodes import PipelineDeps
from underwriting.ports.enrichment import MVRService
from underwriting.ports.llm import LLMClient
from underwriting.ports.repository import CaseRepository
from underwriting.reliability.retry import RetryPolicy, full_jitter

ROOT = Path(__file__).parents[2]
FIXTURES = ROOT / "fixtures"
APPLICATIONS = FIXTURES / "applications"
CONFIG = ROOT / "config"
START = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)

# Stand-in for the enrichment LLM: every description used anywhere in the fixtures.
CANONICAL_EVENTS: dict[str, EventType] = {
    # MVR entries (statute style)
    "39:4-98 SPEEDING 1-14 MPH OVER LIMIT": EventType.SPEEDING_1_TO_14,
    "39:4-98 SPEEDING 15-29 MPH OVER LIMIT": EventType.SPEEDING_15_PLUS,
    "39:4-50 DRIVING WHILE INTOXICATED": EventType.DUI,
    "39:4-97 CARELESS DRIVING": EventType.CARELESS_DRIVING,
    "ACCIDENT - DRIVER AT FAULT": EventType.AT_FAULT_ACCIDENT,
    # claims entries
    "Rear-ended another vehicle at a light": EventType.AT_FAULT_ACCIDENT,
    # applicant disclosures (their own words)
    "Speeding ticket, about 10 over": EventType.SPEEDING_1_TO_14,
    "Speeding ticket on the Parkway, 20 over": EventType.SPEEDING_15_PLUS,
    "DUI arrest": EventType.DUI,
    "Rear-ended someone at a red light, my fault": EventType.AT_FAULT_ACCIDENT,
    "Careless driving ticket": EventType.CARELESS_DRIVING,
}

MAPPING = EventMapping(
    items=[
        MappedDescription(description=text, event_type=event)
        for text, event in CANONICAL_EVENTS.items()
    ]
)
NO_ADJUSTMENT = AdjustmentDraft(
    adjustment=0.0, factor="points", rationale="The base score reflects the record."
)
RATIONALE = RationaleDraft(
    rationale="The decision follows the insurer's rules for the facts on file.",
    reviewer_summary="Start with the first checklist item.",
)


def raw(case_id: str) -> RawApplication:
    return RawApplication.model_validate_json((APPLICATIONS / f"{case_id}.json").read_text())


def _form_date(text: str | None) -> date | None:
    if not text:
        return None
    month, day, year = (int(part) for part in text.split("/"))
    return date(year, month, day)


def _driver(driver: RawDriver) -> ExtractedDriver:
    return ExtractedDriver(
        full_name=driver.full_name,
        date_of_birth=_form_date(driver.date_of_birth),
        license_number=driver.license_number,
        year_first_licensed=int(driver.first_licensed) if driver.first_licensed else None,
        disclosures=(
            None
            if driver.disclosures is None
            else [
                DisclosedEvent(event_date=d, description=disclosure.description)
                for disclosure in driver.disclosures
                if (d := _form_date(disclosure.date)) is not None
            ]
        ),
    )


def _primary_use(text: str | None) -> PrimaryUse | None:
    if not text:
        return None
    lowered = text.lower()
    if "commut" in lowered:
        return PrimaryUse.COMMUTE  # mixed use with any commuting is commute
    if "business" in lowered:
        return PrimaryUse.BUSINESS
    return PrimaryUse.PLEASURE


def extraction(form: RawApplication) -> IntakeExtraction:
    """What a well-behaved Haiku returns for a fixture form."""
    digits = re.sub(r"\D", "", form.annual_mileage or "")
    return IntakeExtraction(
        drivers=[_driver(driver) for driver in form.drivers],
        street=form.street,
        city=form.city,
        state=form.state,
        garaging_zip=form.zip,
        vin=form.vin,
        annual_mileage=int(digits) if digits else None,
        primary_use=_primary_use(form.primary_use),
        ownership=Ownership(form.ownership.lower()) if form.ownership else None,
        anti_theft_devices=[form.anti_theft_devices] if form.anti_theft_devices else None,
        phone=form.phone,
        email=form.email,
    )


def stub_llm(form: RawApplication) -> SchemaStubLLMClient:
    """Canned answers for all four agents on this form."""
    return SchemaStubLLMClient([extraction(form), MAPPING, NO_ADJUSTMENT, RATIONALE])


def deps(
    llm: LLMClient,
    repository: CaseRepository,
    *,
    faults: str = "",
    retry_policy: RetryPolicy | None = None,
    jitter: Callable[[float], float] | None = None,
    mvr: MVRService | None = None,
) -> PipelineDeps:
    clock = FakeClock(START)
    fixtures = FixtureEnrichmentService.from_directory(FIXTURES, sleeper=lambda _s: None)
    return PipelineDeps(
        llm=llm,
        enrichment=EnrichmentPorts(
            mvr=mvr or fixtures.mvr, claims=fixtures.claims, vin=fixtures.vin
        ),
        repository=repository,
        clock=clock,
        schedule=load_points_schedule(CONFIG / "nj_points.yaml"),
        tier_config=load_tier_config(CONFIG / "tier_weights.yaml"),
        sleeper=FakeSleeper(clock),
        fault_plan=FaultPlan(parse_faults(faults)),
        retry_policy=retry_policy or RetryPolicy(),
        jitter=jitter or full_jitter,
    )
