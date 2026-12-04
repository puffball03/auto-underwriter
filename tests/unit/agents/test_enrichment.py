"""Enrichment agent: parallel lookups that retry independently, then a deterministic discrepancy.

The LLM only maps free-text descriptions onto canonical event types; the discrepancy itself comes
from the domain function, so the same records always give the same MATERIAL_DISCREPANCY.
"""

import contextvars
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, date, datetime
from typing import Any

import pytest

from tests.fakes.clock import FakeClock, FakeSleeper
from tests.fakes.enrichment import FakeClaims, FakeMVR, FakeVIN
from tests.fakes.llm import ExplodingLLMClient, SpyLLMClient, StubLLMClient
from underwriting.adapters.fault_injection import FaultInjectingLLMClient, FaultPlan, parse_faults
from underwriting.agents.enrichment import (
    ENRICHMENT_TIMEOUT_S,
    PROMPT_FILE,
    EnrichmentOutput,
    EnrichmentPorts,
    EventMapping,
    MappedDescription,
    enrichment_agent,
)
from underwriting.domain.models import (
    Address,
    Applicant,
    ClaimRecord,
    ClaimsHistory,
    DisclosedEvent,
    Driver,
    DrivingEvent,
    EventType,
    LicenseStatus,
    MVRRecord,
    PrimaryUse,
    RecordedEvent,
    Source,
    Vehicle,
    VehicleRecord,
)
from underwriting.domain.reason_codes import Agent, FailureKind, ReasonCode
from underwriting.ports.enrichment import NotFound
from underwriting.ports.llm import LLMClient
from underwriting.reliability.errors import AgentFailed
from underwriting.reliability.retry import CaseBudget

START = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
APPLICATION_DATE = date(2026, 11, 15)
LOOKBACK_MONTHS = 36

LICENSE = "O2618 90473 35521"
SECOND_LICENSE = "K9034 52718 40026"
VIN = "5YJ3E1EA7LF123456"

SPEEDING_TEXT = "39:4-98 SPEEDING 1-14 MPH OVER LIMIT"
DUI_TEXT = "39:4-50 DRIVING WHILE INTOXICATED"
CLAIM_TEXT = "Rear-ended another vehicle at a light"
DISCLOSED_TEXT = "Speeding ticket, about 10 over"

SPEEDING_DATE = date(2025, 6, 14)
SPEEDING_EVENT = DrivingEvent(event_date=SPEEDING_DATE, event_type=EventType.SPEEDING_1_TO_14)

# What a well-behaved Haiku returns: every description used below, mapped.
MAPPING = EventMapping(
    items=[
        MappedDescription(description=SPEEDING_TEXT, event_type=EventType.SPEEDING_1_TO_14),
        MappedDescription(description=DUI_TEXT, event_type=EventType.DUI),
        MappedDescription(description=CLAIM_TEXT, event_type=EventType.AT_FAULT_ACCIDENT),
        MappedDescription(description=DISCLOSED_TEXT, event_type=EventType.SPEEDING_1_TO_14),
    ]
)


def _driver(
    license_number: str = LICENSE, disclosures: list[DisclosedEvent] | None = None
) -> Driver:
    return Driver(
        full_name="Tomas Ortega",
        date_of_birth=date(1988, 1, 9),
        license_number=license_number,
        year_first_licensed=2014,
        disclosures=disclosures or [],
    )


def _applicant(*drivers: Driver) -> Applicant:
    return Applicant(
        drivers=list(drivers) or [_driver()],
        address=Address(
            street="210 Stelton Rd", city="Piscataway", state="NJ", garaging_zip="08854"
        ),
        vehicle=Vehicle(vin=VIN, annual_mileage=11500, primary_use=PrimaryUse.COMMUTE),
    )


def _mvr(license_number: str = LICENSE, *events: tuple[date, str]) -> MVRRecord:
    return MVRRecord(
        license_number=license_number,
        license_status=LicenseStatus.VALID,
        events=[
            RecordedEvent(event_date=day, description=text, source=Source.MVR)
            for day, text in events
        ],
    )


CLEAN_MVR = _mvr()
SPEEDING_MVR = _mvr(LICENSE, (SPEEDING_DATE, SPEEDING_TEXT))
NO_CLAIMS = ClaimsHistory(license_number=LICENSE)
VEHICLE = VehicleRecord(
    vin=VIN, make="Tesla", model="Model 3", year=2020, value_usd=31000, safety_rating=5
)


def _ports(
    *,
    mvr: FakeMVR | None = None,
    claims: FakeClaims | None = None,
    vin: FakeVIN | None = None,
) -> EnrichmentPorts:
    return EnrichmentPorts(
        mvr=mvr or FakeMVR({LICENSE: CLEAN_MVR}),
        claims=claims or FakeClaims({LICENSE: NO_CLAIMS}),
        vin=vin or FakeVIN({VIN: VEHICLE}),
    )


def _run(
    applicant: Applicant | None = None,
    ports: EnrichmentPorts | None = None,
    llm: LLMClient | None = None,
    **options: Any,
) -> EnrichmentOutput:
    clock = FakeClock(START)
    return enrichment_agent(
        applicant or _applicant(),
        application_date=APPLICATION_DATE,
        lookback_months=LOOKBACK_MONTHS,
        ports=ports or _ports(),
        llm=llm or StubLLMClient({"extraction": MAPPING}),
        budget=CaseBudget(clock, started_at=clock.monotonic()),
        sleeper=FakeSleeper(clock),
        **options,
    )


def _failure(ports: EnrichmentPorts, llm: LLMClient | None = None) -> AgentFailed:
    with pytest.raises(AgentFailed) as caught:
        _run(ports=ports, llm=llm)
    return caught.value


class _CountingExecutor(ThreadPoolExecutor):
    """A real thread pool that counts submissions, to prove lookups go through it."""

    def __init__(self) -> None:
        super().__init__(max_workers=4)
        self.submitted = 0

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        self.submitted += 1
        return super().submit(fn, *args, **kwargs)


TRACE_PARENT: contextvars.ContextVar[str] = contextvars.ContextVar("trace_parent", default="none")


class _ContextSeeingMVR(FakeMVR):
    """Records the context variable each lookup thread sees (spans travel the same way)."""

    def __init__(self, records: dict[str, MVRRecord]) -> None:
        super().__init__(records)
        self.seen: list[str] = []

    def lookup(self, license_number: str, /) -> MVRRecord | NotFound:
        self.seen.append(TRACE_PARENT.get())
        return super().lookup(license_number)


def _under_parent(parent: str, call: Callable[[], object]) -> object:
    """Run ``call`` in a copied context where TRACE_PARENT is set, as a tracer would set a span."""

    def body() -> object:
        TRACE_PARENT.set(parent)
        return call()

    return contextvars.copy_context().run(body)


# ---------- lookups ----------
def test_enrichment_looks_up_the_drivers_mvr():
    mvr = FakeMVR({LICENSE: CLEAN_MVR})

    _run(ports=_ports(mvr=mvr))

    assert mvr.lookups == [LICENSE]


def test_enrichment_looks_up_the_drivers_claims():
    claims = FakeClaims({LICENSE: NO_CLAIMS})

    _run(ports=_ports(claims=claims))

    assert claims.lookups == [LICENSE]


def test_enrichment_looks_up_the_vin():
    vin = FakeVIN({VIN: VEHICLE})

    _run(ports=_ports(vin=vin))

    assert vin.lookups == [VIN]


def test_enrichment_looks_up_every_listed_driver():
    mvr = FakeMVR({LICENSE: CLEAN_MVR, SECOND_LICENSE: _mvr(SECOND_LICENSE)})
    claims = FakeClaims(
        {LICENSE: NO_CLAIMS, SECOND_LICENSE: ClaimsHistory(license_number=SECOND_LICENSE)}
    )

    _run(_applicant(_driver(), _driver(SECOND_LICENSE)), _ports(mvr=mvr, claims=claims))

    assert sorted(mvr.lookups) == sorted([LICENSE, SECOND_LICENSE])


def test_enrichment_submits_every_lookup_to_the_executor():
    executor = _CountingExecutor()

    _run(executor=executor)

    assert executor.submitted == 3  # MVR, claims, VIN for one driver


def test_enrichment_lookup_threads_keep_the_callers_context():
    # Lookup spans stay under the enrichment span only if the context crosses into the threads.
    mvr = _ContextSeeingMVR({LICENSE: CLEAN_MVR})

    _under_parent("enrichment-span", lambda: _run(ports=_ports(mvr=mvr)))

    assert mvr.seen == ["enrichment-span"]


def test_enrichment_keeps_the_vehicle_record():
    assert _run().enrichment.vehicle == VEHICLE


def test_enrichment_keeps_the_mvr_records():
    assert _run(ports=_ports(mvr=FakeMVR({LICENSE: SPEEDING_MVR}))).enrichment.mvr == [SPEEDING_MVR]


# ---------- independent retries ----------
def test_enrichment_claims_recovering_does_not_repeat_the_mvr_lookup():
    mvr = FakeMVR({LICENSE: CLEAN_MVR})
    claims = FakeClaims({LICENSE: NO_CLAIMS}, fail_times={LICENSE: 1})

    _run(ports=_ports(mvr=mvr, claims=claims))

    assert mvr.lookups == [LICENSE]


def test_enrichment_claims_recovering_retries_only_claims():
    claims = FakeClaims({LICENSE: NO_CLAIMS}, fail_times={LICENSE: 1})

    _run(ports=_ports(claims=claims))

    assert claims.lookups == [LICENSE, LICENSE]


def test_enrichment_mvr_recovering_keeps_its_record():
    mvr = FakeMVR({LICENSE: SPEEDING_MVR}, fail_times={LICENSE: 2})

    assert _run(ports=_ports(mvr=mvr)).enrichment.mvr == [SPEEDING_MVR]


def test_enrichment_claims_exhausted_continues_with_claims_unavailable():
    claims = FakeClaims({LICENSE: NO_CLAIMS}, always_fail=[LICENSE])

    assert ReasonCode.CLAIMS_UNAVAILABLE in _run(ports=_ports(claims=claims)).reason_codes


def test_enrichment_claims_exhausted_marks_claims_unavailable():
    claims = FakeClaims({LICENSE: NO_CLAIMS}, always_fail=[LICENSE])

    assert _run(ports=_ports(claims=claims)).enrichment.unavailable == frozenset({Source.CLAIMS})


def test_enrichment_claims_exhausted_still_returns_the_vehicle():
    claims = FakeClaims({LICENSE: NO_CLAIMS}, always_fail=[LICENSE])

    assert _run(ports=_ports(claims=claims)).enrichment.vehicle == VEHICLE


def test_enrichment_claims_exhausted_after_three_attempts():
    claims = FakeClaims({LICENSE: NO_CLAIMS}, always_fail=[LICENSE])

    _run(ports=_ports(claims=claims))

    assert len(claims.lookups) == 3


def test_enrichment_mvr_exhausted_raises_agent_failed():
    failed = _failure(_ports(mvr=FakeMVR({LICENSE: CLEAN_MVR}, always_fail=[LICENSE])))

    assert (failed.agent, failed.error_type) == (Agent.ENRICHMENT, FailureKind.SERVICE_ERROR)


def test_enrichment_vin_exhausted_raises_agent_failed():
    failed = _failure(_ports(vin=FakeVIN({VIN: VEHICLE}, always_fail=[VIN])))

    assert (failed.agent, failed.error_type) == (Agent.ENRICHMENT, FailureKind.SERVICE_ERROR)


# ---------- not found ----------
def test_enrichment_mvr_not_found_is_reported():
    assert _run(ports=_ports(mvr=FakeMVR({}))).reason_codes == [ReasonCode.MVR_NOT_FOUND]


def test_enrichment_mvr_not_found_is_recorded_as_not_found():
    assert _run(ports=_ports(mvr=FakeMVR({}))).enrichment.not_found == frozenset({Source.MVR})


def test_enrichment_mvr_not_found_leaves_no_driver_history():
    assert _run(ports=_ports(mvr=FakeMVR({}))).histories == []


def test_enrichment_vin_not_found_is_reported():
    assert _run(ports=_ports(vin=FakeVIN({}))).reason_codes == [ReasonCode.VIN_NOT_FOUND]


def test_enrichment_vin_not_found_leaves_no_vehicle():
    assert _run(ports=_ports(vin=FakeVIN({}))).enrichment.vehicle is None


def test_enrichment_claims_not_found_is_recorded_without_a_reason_code():
    # Claims not_found only lowers confidence; it is not a refer trigger on its own.
    assert _run(ports=_ports(claims=FakeClaims({}))).reason_codes == []


def test_enrichment_claims_not_found_is_recorded_as_not_found():
    assert _run(ports=_ports(claims=FakeClaims({}))).enrichment.not_found == frozenset(
        {Source.CLAIMS}
    )


def test_enrichment_not_found_is_never_retried():
    mvr = FakeMVR({})

    _run(ports=_ports(mvr=mvr))

    assert mvr.lookups == [LICENSE]


# ---------- the mapping call ----------
def test_enrichment_with_nothing_to_map_never_calls_the_llm():
    _run(llm=ExplodingLLMClient("a clean record has no descriptions to map"))  # raises if called


def test_enrichment_clean_record_has_no_reason_codes():
    assert _run(llm=ExplodingLLMClient("nothing to map")).reason_codes == []


def _spy_with_speeding() -> SpyLLMClient:
    spy = SpyLLMClient({"extraction": MAPPING})
    _run(ports=_ports(mvr=FakeMVR({LICENSE: SPEEDING_MVR})), llm=spy)
    return spy


def test_enrichment_mapping_uses_the_extraction_role():
    assert _spy_with_speeding().calls[0].role == "extraction"


def test_enrichment_mapping_asks_for_the_mapping_schema():
    assert _spy_with_speeding().calls[0].schema is EventMapping


def test_enrichment_mapping_uses_the_five_second_timeout():
    assert _spy_with_speeding().calls[0].timeout_s == pytest.approx(ENRICHMENT_TIMEOUT_S)


def test_enrichment_mapping_labels_its_prompt_version():
    assert _spy_with_speeding().calls[0].prompt_version == "enrichment_v1"


def test_enrichment_mapping_system_message_is_the_prompt_file():
    assert _spy_with_speeding().calls[0].messages[0].content == PROMPT_FILE.read_text().strip()


def test_enrichment_mapping_sends_each_description():
    assert SPEEDING_TEXT in _spy_with_speeding().calls[0].prompt_text


def test_enrichment_mapping_sends_a_repeated_description_once():
    mvr = _mvr(LICENSE, (SPEEDING_DATE, SPEEDING_TEXT), (date(2024, 2, 1), SPEEDING_TEXT))
    spy = SpyLLMClient({"extraction": MAPPING})

    _run(ports=_ports(mvr=FakeMVR({LICENSE: mvr})), llm=spy)

    assert spy.calls[0].prompt_text.count(SPEEDING_TEXT) == 1


def test_enrichment_prompt_lists_every_canonical_event_type():
    prompt = PROMPT_FILE.read_text()

    assert [event.value for event in EventType if event.value not in prompt] == []


def test_enrichment_maps_record_descriptions_into_driver_history():
    output = _run(ports=_ports(mvr=FakeMVR({LICENSE: SPEEDING_MVR})))

    assert output.histories[0].records == [SPEEDING_EVENT]


def test_enrichment_maps_disclosures_into_driver_history():
    disclosure = DisclosedEvent(event_date=SPEEDING_DATE, description=DISCLOSED_TEXT)

    output = _run(_applicant(_driver(disclosures=[disclosure])))

    assert output.histories[0].disclosures == [SPEEDING_EVENT]


def test_enrichment_maps_claims_into_driver_records():
    claims = ClaimsHistory(
        license_number=LICENSE,
        claims=[ClaimRecord(claim_date=date(2025, 3, 2), description=CLAIM_TEXT, at_fault=True)],
    )

    output = _run(ports=_ports(claims=FakeClaims({LICENSE: claims})))

    assert output.histories[0].records == [
        DrivingEvent(event_date=date(2025, 3, 2), event_type=EventType.AT_FAULT_ACCIDENT)
    ]


def test_enrichment_driver_history_takes_license_status_from_the_mvr():
    suspended = CLEAN_MVR.model_copy(update={"license_status": LicenseStatus.SUSPENDED})

    output = _run(ports=_ports(mvr=FakeMVR({LICENSE: suspended})))

    assert output.histories[0].license_status is LicenseStatus.SUSPENDED


def test_enrichment_unmapped_description_gets_one_repair_attempt():
    incomplete = EventMapping(items=[])
    spy = SpyLLMClient({"extraction": incomplete})

    with pytest.raises(AgentFailed):
        _run(ports=_ports(mvr=FakeMVR({LICENSE: SPEEDING_MVR})), llm=spy)

    assert len(spy.calls) == 2


def test_enrichment_unmapped_description_fails_as_schema_invalid():
    llm = StubLLMClient({"extraction": EventMapping(items=[])})

    failed = _failure(_ports(mvr=FakeMVR({LICENSE: SPEEDING_MVR})), llm)

    assert failed.error_type is FailureKind.SCHEMA_INVALID


def test_enrichment_mapping_timeout_escalates_as_an_enrichment_timeout():
    llm = FaultInjectingLLMClient(
        StubLLMClient({"extraction": MAPPING}),
        FaultPlan(parse_faults("enrichment:timeout:APP-0004:always")),
        agent=Agent.ENRICHMENT,
        case_id="APP-0004",
    )

    failed = _failure(_ports(mvr=FakeMVR({LICENSE: SPEEDING_MVR})), llm)

    assert failed.reason_codes == [ReasonCode.ESCALATED_ENRICHMENT_TIMEOUT]


# ---------- discrepancy ----------
def test_enrichment_undisclosed_mvr_event_is_a_material_discrepancy():
    output = _run(ports=_ports(mvr=FakeMVR({LICENSE: SPEEDING_MVR})))

    assert output.reason_codes == [ReasonCode.MATERIAL_DISCREPANCY]


def test_enrichment_undisclosed_mvr_event_is_listed_as_the_discrepancy():
    output = _run(ports=_ports(mvr=FakeMVR({LICENSE: SPEEDING_MVR})))

    assert output.discrepancies == [SPEEDING_EVENT]


def test_enrichment_disclosed_event_is_not_a_discrepancy():
    disclosure = DisclosedEvent(event_date=SPEEDING_DATE, description=DISCLOSED_TEXT)

    output = _run(
        _applicant(_driver(disclosures=[disclosure])),
        _ports(mvr=FakeMVR({LICENSE: SPEEDING_MVR})),
    )

    assert output.discrepancies == []


def test_enrichment_event_older_than_the_lookback_is_not_a_discrepancy():
    old = _mvr(LICENSE, (date(2022, 1, 10), SPEEDING_TEXT))

    assert _run(ports=_ports(mvr=FakeMVR({LICENSE: old}))).discrepancies == []


def test_enrichment_undisclosed_dui_is_a_material_discrepancy():
    dui = _mvr(LICENSE, (date(2025, 11, 20), DUI_TEXT))

    assert _run(ports=_ports(mvr=FakeMVR({LICENSE: dui}))).reason_codes == [
        ReasonCode.MATERIAL_DISCREPANCY
    ]


def test_enrichment_same_records_give_the_same_discrepancy_every_time():
    ports = _ports(mvr=FakeMVR({LICENSE: SPEEDING_MVR}))

    assert _run(ports=ports).discrepancies == _run(ports=ports).discrepancies


# ---------- real model (slow, paid) ----------
@pytest.mark.slow
@pytest.mark.eval
def test_real_enrichment_maps_an_undisclosed_mvr_speeding_ticket_to_a_discrepancy(
    real_llm: LLMClient,
):
    # Haiku must read "39:4-98 SPEEDING 1-14 MPH OVER LIMIT" as speeding_1_to_14.
    output = _run(ports=_ports(mvr=FakeMVR({LICENSE: SPEEDING_MVR})), llm=real_llm)

    assert output.discrepancies == [SPEEDING_EVENT]
