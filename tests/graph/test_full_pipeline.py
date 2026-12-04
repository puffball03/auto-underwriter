"""Graph: the full pipeline, intake through recommendation, over the fixture world.

Eligibility is code; risk scoring is skipped on a deny; recommendation always explains the
outcome the decision policy chose. Failed agents escalate (see test_escalation.py). All nine
catalog applications are locked to their exact decision and reason codes, and no LLM fake can
get an eligible person denied.
"""

from collections.abc import Callable
from datetime import date

import pytest
import yaml
from opentelemetry.sdk.trace import ReadableSpan

from tests.fakes.enrichment import FakeMVR
from tests.fakes.llm import SchemaStubLLMClient
from tests.fakes.repository import InMemoryCaseRepository
from tests.support.fixture_world import (
    APPLICATIONS,
    MAPPING,
    RATIONALE,
    deps,
    extraction,
    raw,
    stub_llm,
)
from underwriting.adapters.offline_llm import OfflineLLMClient
from underwriting.agents.recommendation import RationaleDraft
from underwriting.agents.risk_scoring import AdjustmentDraft
from underwriting.domain.eligibility import PAIP_NOTE
from underwriting.domain.models import (
    CaseRecord,
    GuardOutcome,
    LicenseStatus,
    MVRRecord,
    Outcome,
    RawApplication,
    RecordedEvent,
    Source,
    Status,
    Tier,
)
from underwriting.domain.reason_codes import ReasonCode
from underwriting.graph.build import run_case
from underwriting.ports.llm import LLMClient
from underwriting.tracing.exporter import CourseFormatSpanExporter

Spans = Callable[[], list[ReadableSpan]]
EXPECTED = yaml.safe_load((APPLICATIONS / "expected_outcomes.yaml").read_text())


def _run(case_id: str, *, faults: str = "") -> tuple[CaseRecord, InMemoryCaseRepository]:
    form = raw(case_id)
    repository = InMemoryCaseRepository()
    return run_case(form, deps(stub_llm(form), repository, faults=faults)), repository


def _outcome(case: CaseRecord) -> Outcome | None:
    return case.decision.outcome if case.decision else None


def _codes(case: CaseRecord) -> list[ReasonCode]:
    return case.decision.reason_codes if case.decision else []


def _exporter(spans: Spans) -> CourseFormatSpanExporter:
    exporter = CourseFormatSpanExporter()
    exporter.export(spans())
    return exporter


def _step(spans: Spans, case_id: str, step: str) -> dict[str, object]:
    records = [r for r in _exporter(spans).records(case_id) if r["step"] == step]
    assert len(records) == 1, f"expected one {step} record, got {len(records)}"
    return records[0]


def _points(case: CaseRecord) -> list[int]:
    return [driver.points for driver in case.eligibility.drivers] if case.eligibility else []


def _rationale(case: CaseRecord) -> str:
    return case.decision.rationale if case.decision else ""


def _span_names(spans: Spans) -> set[str]:
    return {span.name for span in spans()}


def _parent_of(spans: Spans, name: str) -> str | None:
    finished = spans()
    names = {span.context.span_id: span.name for span in finished if span.context}
    matches = [span for span in finished if span.name == name]
    assert len(matches) == 1, f"expected one {name} span, got {len(matches)}"
    parent = matches[0].parent
    return names.get(parent.span_id) if parent else None


# ---------- eligibility gate ----------
def test_pipeline_eligibility_writes_the_guard_outcome():
    case, _ = _run("APP-0001")

    assert (case.eligibility.guard_outcome if case.eligibility else None) is GuardOutcome.ELIGIBLE


def test_pipeline_eligibility_counts_points_from_both_sources():
    case, _ = _run("APP-0003")

    assert _points(case) == [7]


def test_pipeline_eligibility_span_sits_under_its_node(finished_spans: Spans):
    _run("APP-0001")

    assert _parent_of(finished_spans, "eligibility") == "eligibility_gate"


# ---------- risk scoring ----------
def test_pipeline_risk_scoring_writes_the_risk():
    case, _ = _run("APP-0001")

    assert (case.risk.tier if case.risk else None) is Tier.PREFERRED


def test_pipeline_risk_scoring_span_sits_under_its_node(finished_spans: Spans):
    _run("APP-0001")

    assert _parent_of(finished_spans, "risk_scoring_agent") == "risk_scoring"


def test_pipeline_risk_scoring_recovers_from_one_timeout(finished_spans: Spans):
    _run("APP-0001", faults="risk_scoring:timeout:APP-0001:once")

    assert _step(finished_spans, "APP-0001", "risk_assessment")["status"] == "ok"


def test_pipeline_risk_scoring_exhausted_escalates_to_a_refer():
    # The escalation route itself is covered in test_escalation.py.
    case, _ = _run("APP-0001", faults="risk_scoring:timeout:APP-0001:always")

    assert _outcome(case) is Outcome.REFER


# ---------- recommendation ----------
def test_pipeline_recommendation_span_sits_under_its_node(finished_spans: Spans):
    _run("APP-0001")

    assert _parent_of(finished_spans, "recommendation_agent") == "recommendation"


def test_pipeline_happy_path_approves_preferred():
    case, _ = _run("APP-0001")

    assert (_outcome(case), case.decision.tier if case.decision else None) == (
        Outcome.APPROVE,
        Tier.PREFERRED,
    )


def test_pipeline_happy_path_completes_the_case():
    case, _ = _run("APP-0001")

    assert case.status is Status.COMPLETED


def test_pipeline_upserts_the_row_on_creation_and_after_every_node():
    _, repository = _run("APP-0001")

    assert len(repository.saves) == 6  # creation + five nodes


def test_pipeline_records_the_decision_audit():
    _, repository = _run("APP-0001")

    assert [(audit.case_id, audit.outcome) for audit in repository.list_decisions()] == [
        ("APP-0001", Outcome.APPROVE)
    ]


def test_pipeline_audit_names_the_recommendation_prompt():
    _, repository = _run("APP-0001")

    assert repository.list_decisions()[0].prompt_version == "recommendation_v1"


def test_pipeline_approval_queues_no_referral():
    _, repository = _run("APP-0001")

    assert repository.list_referrals() == []


def test_pipeline_happy_path_trace_reads_as_five_steps(finished_spans: Spans):
    _run("APP-0001")

    assert [record["step"] for record in _exporter(finished_spans).records("APP-0001")] == [
        "intake",
        "enrichment",
        "eligibility",
        "risk_assessment",
        "recommendation",
    ]


def test_pipeline_router_records_the_branch_after_eligibility(finished_spans: Spans):
    _run("APP-0001")

    assert "route_after_eligibility" in _span_names(finished_spans)


# ---------- deny skips risk scoring ----------
def test_pipeline_deny_skips_risk_scoring():
    case, _ = _run("APP-0003")

    assert case.risk is None


def test_pipeline_deny_has_no_risk_scoring_span(finished_spans: Spans):
    _run("APP-0003")

    assert {"risk_scoring", "risk_scoring_agent"}.isdisjoint(_span_names(finished_spans))


def test_pipeline_deny_summary_table_shows_risk_scoring_not_run(finished_spans: Spans):
    _run("APP-0003")

    assert "risk_scoring: not run (deny)" in _exporter(finished_spans).summary_table("APP-0003")


def test_pipeline_deny_router_still_records_its_branch(finished_spans: Spans):
    _run("APP-0003")

    assert "route_after_eligibility" in _span_names(finished_spans)


def test_pipeline_deny_still_runs_recommendation():
    case, _ = _run("APP-0003")

    assert _outcome(case) is Outcome.DENY


def test_pipeline_deny_explains_with_the_paip_note():
    case, _ = _run("APP-0002")

    assert _rationale(case).endswith(PAIP_NOTE)


def test_pipeline_deny_completes_the_case():
    case, _ = _run("APP-0003")

    assert case.status is Status.COMPLETED


# ---------- refer ----------
def test_pipeline_refer_queues_a_referral():
    _, repository = _run("APP-0004")

    assert [referral.case_id for referral in repository.list_referrals()] == ["APP-0004"]


def test_pipeline_refer_attaches_the_checklist():
    case, _ = _run("APP-0004")

    assert "Verify undisclosed speeding 1 to 14 mph over on 2025-06-14 with the applicant." in (
        case.decision.reviewer_checklist if case.decision else []
    )


def test_pipeline_missing_vin_refers_from_intake():
    # Primary code first; the form's missing optional fields also add LOW_CONFIDENCE.
    case, _ = _run("APP-0009")

    assert _codes(case)[:1] == [ReasonCode.MISSING_REQUIRED_FIELD]


def test_pipeline_missing_vin_skips_the_middle_steps(finished_spans: Spans):
    _run("APP-0009")

    assert [record["step"] for record in _exporter(finished_spans).records("APP-0009")] == [
        "intake",
        "recommendation",
    ]


# ---------- all nine applications reach their catalog decision ----------
ALL_CASES = sorted(EXPECTED)
APPROVALS = [case_id for case_id in ALL_CASES if EXPECTED[case_id]["outcome"] == "approve"]
CATALOG_CODES = {
    case_id: [ReasonCode(code) for code in EXPECTED[case_id]["reason_codes"]]
    for case_id in ALL_CASES
}


def _catalog_run(case_id: str) -> CaseRecord:
    """The case run as the demo runs it, with its catalog fault (APP-0007, APP-0008)."""
    case, _ = _run(case_id, faults=EXPECTED[case_id]["fault"] or "")
    return case


def _tier(case: CaseRecord) -> Tier | None:
    return case.decision.tier if case.decision else None


def _risk_score(case: CaseRecord) -> float | None:
    return case.decision.risk_score if case.decision else None


@pytest.mark.parametrize("case_id", ALL_CASES)
def test_pipeline_reaches_the_catalog_outcome(case_id: str):
    assert _outcome(_catalog_run(case_id)) is Outcome(EXPECTED[case_id]["outcome"])


@pytest.mark.parametrize("case_id", ALL_CASES)
def test_pipeline_gives_exactly_the_catalog_reason_codes_in_order(case_id: str):
    assert _codes(_catalog_run(case_id)) == CATALOG_CODES[case_id]


@pytest.mark.parametrize("case_id", APPROVALS)
def test_pipeline_approval_reaches_the_catalog_tier(case_id: str):
    assert _tier(_catalog_run(case_id)) is Tier(EXPECTED[case_id]["tier"])


def test_pipeline_app_0002_deny_has_no_tier():
    assert _tier(_catalog_run("APP-0002")) is None


def test_pipeline_app_0002_deny_has_no_risk_score():
    assert _risk_score(_catalog_run("APP-0002")) is None


# ---------- APP-0004 variant: an undisclosed DUI on the MVR ----------
ORTEGA = "O2618 90473 35521"  # APP-0004's applicant, who discloses nothing


def _app_0004_with_undisclosed_dui() -> CaseRecord:
    """APP-0004 (applied 2026-11-15) with an MVR showing only a DUI 12 months earlier."""
    form = raw("APP-0004")
    dui = RecordedEvent(
        event_date=date(2025, 11, 15),
        description="39:4-50 DRIVING WHILE INTOXICATED",
        source=Source.MVR,
    )
    mvr = FakeMVR(
        {ORTEGA: MVRRecord(license_number=ORTEGA, license_status=LicenseStatus.VALID, events=[dui])}
    )
    return run_case(form, deps(stub_llm(form), InMemoryCaseRepository(), mvr=mvr))


def test_pipeline_app_0004_with_an_undisclosed_dui_denies():
    assert _outcome(_app_0004_with_undisclosed_dui()) is Outcome.DENY


def test_pipeline_app_0004_with_an_undisclosed_dui_cites_the_disqualifier():
    assert ReasonCode.DISQUALIFIER_DUI in _codes(_app_0004_with_undisclosed_dui())


def test_pipeline_app_0004_with_an_undisclosed_dui_cites_the_discrepancy():
    assert ReasonCode.MATERIAL_DISCREPANCY in _codes(_app_0004_with_undisclosed_dui())


# ---------- invariant: no eligible person is ever denied ----------
def _answers(
    form: RawApplication, *, adjustment: float = 0.0, rationale: str | None = None
) -> SchemaStubLLMClient:
    """Canned answers for all four agents, with the risk adjustment or rationale overridden."""
    return SchemaStubLLMClient(
        [
            extraction(form),
            MAPPING,
            AdjustmentDraft(adjustment=adjustment, factor="points", rationale="Adjusted."),
            RationaleDraft(rationale=rationale) if rationale else RATIONALE,
        ]
    )


# Every way an LLM could push an outcome: the bounded adjustment at both edges, one far out of
# bounds (clamped by code), a rationale arguing for denial, and the offline rule-based model.
LLM_FAKES: dict[str, Callable[[RawApplication], LLMClient]] = {
    "canonical-stub": stub_llm,
    "max-upward-adjustment": lambda form: _answers(form, adjustment=0.05),
    "max-downward-adjustment": lambda form: _answers(form, adjustment=-0.05),
    "out-of-bounds-adjustment": lambda form: _answers(form, adjustment=0.9),
    "rationale-urging-denial": lambda form: _answers(
        form, rationale="This applicant is far too risky and must be denied."
    ),
    "offline-model": lambda _form: OfflineLLMClient(),
}


def _eligible(case: CaseRecord) -> bool:
    """The applicant passed the gate (a REFER guard means only another driver failed)."""
    return case.eligibility is not None and case.eligibility.guard_outcome is not GuardOutcome.DENY


@pytest.mark.parametrize("case_id", ALL_CASES)
@pytest.mark.parametrize("fake", LLM_FAKES)
def test_invariant_no_eligible_person_is_denied(fake: str, case_id: str):
    form = raw(case_id)
    llm = LLM_FAKES[fake](form)

    case = run_case(
        form, deps(llm, InMemoryCaseRepository(), faults=EXPECTED[case_id]["fault"] or "")
    )

    assert not (_eligible(case) and _outcome(case) is Outcome.DENY)


# ---------- real model (slow, paid) ----------
@pytest.mark.slow
@pytest.mark.eval
def test_real_pipeline_approves_app_0001_at_preferred(real_llm: LLMClient):
    case = run_case(raw("APP-0001"), deps(real_llm, InMemoryCaseRepository()))

    assert (_outcome(case), _tier(case)) == (Outcome.APPROVE, Tier.PREFERRED)
