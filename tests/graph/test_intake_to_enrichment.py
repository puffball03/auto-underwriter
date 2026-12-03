"""Graph: intake hands off to enrichment through the shared store, with a legible trace.

Runs the real LangGraph graph over the real fixture world (applications, MVR, claims and VIN
records) with a schema-keyed stub LLM and the in-memory repository.
"""

from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

from opentelemetry.sdk.trace import ReadableSpan

from tests.fakes.clock import FakeClock, FakeSleeper
from tests.fakes.llm import SchemaStubLLMClient
from tests.fakes.repository import InMemoryCaseRepository
from underwriting.adapters.fault_injection import FaultPlan, parse_faults
from underwriting.adapters.fixture_enrichment import FixtureEnrichmentService
from underwriting.agents.enrichment import EnrichmentPorts, EventMapping, MappedDescription
from underwriting.agents.intake import ExtractedDriver, IntakeExtraction
from underwriting.domain.models import (
    CaseRecord,
    DrivingEvent,
    EventType,
    Ownership,
    PrimaryUse,
    RawApplication,
    Status,
)
from underwriting.domain.reason_codes import Agent, FailureKind, ReasonCode
from underwriting.graph.build import run_case
from underwriting.graph.nodes import PipelineDeps
from underwriting.ports.llm import LLMClient
from underwriting.tracing.exporter import CourseFormatSpanExporter

Spans = Callable[[], list[ReadableSpan]]
ROOT = Path(__file__).parents[2]
FIXTURES = ROOT / "fixtures"
START = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def _raw(case_id: str) -> RawApplication:
    path = FIXTURES / "applications" / f"{case_id}.json"
    return RawApplication.model_validate_json(path.read_text())


def _extraction(raw: RawApplication) -> IntakeExtraction:
    """What a well-behaved Haiku returns for a fixture applicant (one driver)."""
    driver = raw.drivers[0]
    month, day, year = (int(part) for part in (driver.date_of_birth or "").split("/"))
    return IntakeExtraction(
        drivers=[
            ExtractedDriver(
                full_name=driver.full_name,
                date_of_birth=date(year, month, day),
                license_number=driver.license_number,
                year_first_licensed=int(driver.first_licensed or "0"),
                disclosures=[],
            )
        ],
        street=raw.street,
        city=raw.city,
        state=raw.state,
        garaging_zip=raw.zip,
        vin=raw.vin,
        annual_mileage=int("".join(ch for ch in raw.annual_mileage or "0" if ch.isdigit())),
        primary_use=PrimaryUse.COMMUTE,
        ownership=Ownership.LEASED,
        phone=raw.phone,
        email=raw.email,
    )


MAPPING = EventMapping(
    items=[
        MappedDescription(
            description="39:4-98 SPEEDING 1-14 MPH OVER LIMIT",
            event_type=EventType.SPEEDING_1_TO_14,
        )
    ]
)


def _deps(
    llm: LLMClient,
    repository: InMemoryCaseRepository,
    *,
    faults: str = "",
) -> PipelineDeps:
    clock = FakeClock(START)
    fixtures = FixtureEnrichmentService.from_directory(FIXTURES, sleeper=lambda _s: None)
    return PipelineDeps(
        llm=llm,
        enrichment=EnrichmentPorts(mvr=fixtures.mvr, claims=fixtures.claims, vin=fixtures.vin),
        repository=repository,
        clock=clock,
        sleeper=FakeSleeper(clock),
        lookback_months=36,
        fault_plan=FaultPlan(parse_faults(faults)),
    )


def _run(case_id: str, *, faults: str = "") -> tuple[CaseRecord, InMemoryCaseRepository]:
    raw = _raw(case_id)
    repository = InMemoryCaseRepository()
    llm = SchemaStubLLMClient([_extraction(raw), MAPPING])
    return run_case(raw, _deps(llm, repository, faults=faults)), repository


def _vin(case: CaseRecord) -> str | None:
    return case.applicant.vehicle.vin if case.applicant else None


def _span_parents(spans: list[ReadableSpan]) -> dict[str, str | None]:
    names = {span.context.span_id: span.name for span in spans if span.context}
    return {span.name: names.get(span.parent.span_id) if span.parent else None for span in spans}


# ---------- handoff through the store ----------
def test_graph_intake_writes_the_applicant():
    case, _ = _run("APP-0001")

    assert _vin(case) == "1HGCV1F34MA012345"


def test_graph_enrichment_writes_the_vehicle():
    case, _ = _run("APP-0001")

    assert (case.enrichment.vehicle if case.enrichment else None) is not None


def test_graph_case_is_still_in_progress_after_two_nodes():
    case, _ = _run("APP-0001")

    assert case.status is Status.IN_PROGRESS


def test_graph_upserts_the_row_on_creation_and_after_each_node():
    _, repository = _run("APP-0001")

    assert len(repository.saves) == 3


def test_graph_keeps_one_row_per_case():
    _, repository = _run("APP-0001")

    assert list(repository.cases) == ["APP-0001"]


def test_graph_last_save_is_the_final_case():
    case, repository = _run("APP-0001")

    assert repository.saves[-1] == case


def test_graph_intake_save_lands_before_enrichment_runs():
    # The handoff: enrichment reads the applicant intake wrote to the record.
    _, repository = _run("APP-0001")
    after_intake = repository.saves[1]

    assert (after_intake.applicant is not None, after_intake.enrichment) == (True, None)


def test_graph_enrichment_records_discrepancies_on_the_case():
    case, _ = _run("APP-0004")

    assert case.discrepancies == [
        DrivingEvent(event_date=date(2025, 6, 14), event_type=EventType.SPEEDING_1_TO_14)
    ]


def test_graph_missing_vin_stops_before_enrichment():
    case, _ = _run("APP-0009")

    assert case.enrichment is None


def test_graph_missing_vin_records_the_missing_field():
    case, _ = _run("APP-0009")

    assert case.missing_fields == ["vehicle.vin"]


def test_graph_missing_vin_saves_twice():
    _, repository = _run("APP-0009")

    assert len(repository.saves) == 2


def test_graph_intake_recovers_from_one_timeout():
    case, _ = _run("APP-0001", faults="intake:timeout:APP-0001:once")

    assert case.applicant is not None


# ---------- failures stay inside the graph ----------
def test_graph_intake_exhausted_records_the_agent_error():
    case, _ = _run("APP-0001", faults="intake:timeout:APP-0001:always")

    assert [(error.agent, error.error_type) for error in case.errors] == [
        (Agent.INTAKE, FailureKind.TIMEOUT)
    ]


def test_graph_intake_exhausted_keeps_the_escalation_code():
    case, _ = _run("APP-0001", faults="intake:timeout:APP-0001:always")

    assert case.errors[0].reason_codes == [ReasonCode.ESCALATED_INTAKE_TIMEOUT]


def test_graph_intake_exhausted_sets_needs_review():
    case, _ = _run("APP-0001", faults="intake:timeout:APP-0001:always")

    assert case.status is Status.NEEDS_REVIEW


def test_graph_intake_exhausted_skips_enrichment():
    case, _ = _run("APP-0001", faults="intake:timeout:APP-0001:always")

    assert case.enrichment is None


def test_graph_mvr_exhausted_records_an_enrichment_service_error():
    case, _ = _run("APP-0001", faults="mvr:service_error:APP-0001:always")

    assert [(error.agent, error.error_type) for error in case.errors] == [
        (Agent.ENRICHMENT, FailureKind.SERVICE_ERROR)
    ]


def test_graph_mvr_exhausted_keeps_the_intake_result():
    # Partial results survive failure: the reviewer starts from what intake produced.
    case, _ = _run("APP-0001", faults="mvr:service_error:APP-0001:always")

    assert case.applicant is not None


def test_graph_mvr_exhausted_saves_the_needs_review_row():
    _, repository = _run("APP-0001", faults="mvr:service_error:APP-0001:always")

    assert repository.saves[-1].status is Status.NEEDS_REVIEW


# ---------- trace ----------
def test_graph_agent_spans_sit_under_their_node_spans(finished_spans: Spans):
    _run("APP-0001")

    parents = _span_parents(finished_spans())

    assert (parents["intake_agent"], parents["enrichment_agent"]) == ("intake", "enrichment")


def test_graph_node_spans_sit_under_the_graph_run(finished_spans: Spans):
    _run("APP-0001")

    parents = _span_parents(finished_spans())

    assert (parents["intake"], parents["enrichment"]) == ("LangGraph", "LangGraph")


def test_graph_router_records_its_branch_in_a_span(finished_spans: Spans):
    _run("APP-0001")

    assert "route_after_intake" in {span.name for span in finished_spans()}


def test_graph_trace_reads_as_two_steps(finished_spans: Spans):
    _run("APP-0001")
    exporter = CourseFormatSpanExporter()
    exporter.export(finished_spans())

    assert [record["step"] for record in exporter.records("APP-0001")] == ["intake", "enrichment"]


def test_graph_intake_record_input_is_the_raw_form(finished_spans: Spans):
    _run("APP-0001")
    exporter = CourseFormatSpanExporter()
    exporter.export(finished_spans())

    assert exporter.records("APP-0001")[0]["input"]["vin"] == "1HGCV1F34MA012345"


def test_graph_enrichment_record_input_is_the_applicant(finished_spans: Spans):
    _run("APP-0001")
    exporter = CourseFormatSpanExporter()
    exporter.export(finished_spans())

    enrichment_input = exporter.records("APP-0001")[1]["input"]

    assert enrichment_input["vehicle"]["vin"] == "1HGCV1F34MA012345"
