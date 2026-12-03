"""Graph: retry, then escalate. No agent failure ever escapes the graph.

Any agent that exhausts its retries turns the case into a clearly flagged refer, written by code
in ``escalate_to_human`` (the reasoning model has no fallback), with the reviewer checklist and
a row on the referral queue. Faults are injected per agent with the demo's FAULT_INJECTION.
"""

from collections.abc import Callable

import pytest
import yaml
from opentelemetry.sdk.trace import ReadableSpan

from tests.fakes.llm import SchemaStubLLMClient
from tests.fakes.repository import InMemoryCaseRepository
from tests.support.fixture_world import APPLICATIONS, deps, raw, stub_llm
from underwriting.agents.recommendation import RationaleDraft
from underwriting.domain.models import CaseRecord, Outcome, Status
from underwriting.domain.reason_codes import ReasonCode
from underwriting.graph.build import run_case
from underwriting.reliability.retry import RetryPolicy
from underwriting.tracing.exporter import CourseFormatSpanExporter

Spans = Callable[[], list[ReadableSpan]]
EXPECTED = yaml.safe_load((APPLICATIONS / "expected_outcomes.yaml").read_text())

# (case, fault, expected escalation code): one failing fake per LLM node, plus a lookup.
FAILURES = [
    pytest.param(
        "APP-0001",
        "intake:timeout:APP-0001:always",
        ReasonCode.ESCALATED_INTAKE_TIMEOUT,
        id="intake",
    ),
    pytest.param(
        # APP-0004 has an MVR description to map, so the enrichment LLM is called.
        "APP-0004",
        "enrichment:timeout:APP-0004:always",
        ReasonCode.ESCALATED_ENRICHMENT_TIMEOUT,
        id="enrichment-llm",
    ),
    pytest.param(
        "APP-0001",
        "mvr:service_error:APP-0001:always",
        ReasonCode.ESCALATED_ENRICHMENT_SERVICE_ERROR,
        id="enrichment-mvr-lookup",
    ),
    pytest.param(
        "APP-0001",
        "risk_scoring:timeout:APP-0001:always",
        ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT,
        id="risk-scoring",
    ),
    pytest.param(
        "APP-0001",
        "recommendation:rate_limit:APP-0001:always",
        ReasonCode.ESCALATED_RECOMMENDATION_RATE_LIMIT,
        id="recommendation",
    ),
]


def _run(
    case_id: str,
    faults: str,
    *,
    retry_policy: RetryPolicy | None = None,
    jitter: Callable[[float], float] | None = None,
) -> tuple[CaseRecord, InMemoryCaseRepository, SchemaStubLLMClient]:
    form = raw(case_id)
    repository = InMemoryCaseRepository()
    llm = stub_llm(form)
    pipeline = deps(llm, repository, faults=faults, retry_policy=retry_policy, jitter=jitter)
    return run_case(form, pipeline), repository, llm


def _over_budget(case_id: str, faults: str) -> CaseRecord:
    # 40s backoff, always at the top of the window: the second retry would start past 60s.
    case, _, _ = _run(
        case_id,
        faults,
        retry_policy=RetryPolicy(base_delay_s=40.0, max_delay_s=40.0),
        jitter=lambda ceiling: ceiling,
    )
    return case


def _codes(case: CaseRecord) -> list[ReasonCode]:
    return case.decision.reason_codes if case.decision else []


def _checklist(case: CaseRecord) -> list[str]:
    return case.decision.reviewer_checklist if case.decision else []


def _records(spans: Spans, case_id: str) -> list[dict[str, object]]:
    exporter = CourseFormatSpanExporter()
    exporter.export(spans())
    return exporter.records(case_id)


def _step(spans: Spans, case_id: str, step: str) -> dict[str, object]:
    records = [record for record in _records(spans, case_id) if record["step"] == step]
    assert len(records) == 1, f"expected one {step} record, got {len(records)}"
    return records[0]


def _named(spans: Spans, name: str) -> list[ReadableSpan]:
    return [span for span in spans() if span.name == name]


def _parent_names(spans: Spans, name: str) -> list[str | None]:
    finished = spans()
    names = {span.context.span_id: span.name for span in finished if span.context}
    return [
        names.get(span.parent.span_id) if span.parent else None
        for span in finished
        if span.name == name
    ]


APP_0007_FAULT = EXPECTED["APP-0007"]["fault"]


# ---------- every LLM node: retry, then escalate ----------
@pytest.mark.parametrize(("case_id", "fault", "code"), FAILURES)
def test_escalation_failed_agent_refers(case_id: str, fault: str, code: ReasonCode):
    case, _, _ = _run(case_id, fault)

    assert (case.decision.outcome if case.decision else None) is Outcome.REFER


@pytest.mark.parametrize(("case_id", "fault", "code"), FAILURES)
def test_escalation_leads_with_the_escalation_code(case_id: str, fault: str, code: ReasonCode):
    case, _, _ = _run(case_id, fault)

    assert _codes(case)[:1] == [code]


@pytest.mark.parametrize(("case_id", "fault", "code"), FAILURES)
def test_escalation_completes_the_case(case_id: str, fault: str, code: ReasonCode):
    case, _, _ = _run(case_id, fault)

    assert case.status is Status.COMPLETED


@pytest.mark.parametrize(("case_id", "fault", "code"), FAILURES)
def test_escalation_queues_a_referral(case_id: str, fault: str, code: ReasonCode):
    _, repository, _ = _run(case_id, fault)

    assert [referral.reason_codes[:1] for referral in repository.list_referrals()] == [[code]]


@pytest.mark.parametrize(("case_id", "fault", "code"), FAILURES)
def test_escalation_records_a_decision_audit_without_a_model(
    case_id: str, fault: str, code: ReasonCode
):
    # The escalation decision is written by code, so no model is on the audit row.
    _, repository, _ = _run(case_id, fault)

    assert [audit.model for audit in repository.list_decisions()] == [None]


@pytest.mark.parametrize(("case_id", "fault", "code"), FAILURES)
def test_escalation_saves_a_needs_review_row_before_escalating(
    case_id: str, fault: str, code: ReasonCode
):
    _, repository, _ = _run(case_id, fault)

    assert Status.NEEDS_REVIEW in [save.status for save in repository.saves]


@pytest.mark.parametrize(("case_id", "fault", "code"), FAILURES)
def test_escalation_keeps_the_agent_error_on_the_record(case_id: str, fault: str, code: ReasonCode):
    case, _, _ = _run(case_id, fault)

    assert [error.reason_codes[0] for error in case.errors] == [code]


# ---------- non-retryable rejections escalate too ----------
# The provider refusing the request itself (e.g. a deployment that does not exist) is never
# retried, but it must still end as a flagged refer rather than an exception.
REJECTIONS = [
    pytest.param("APP-0001", "intake", id="intake"),
    pytest.param("APP-0004", "enrichment", id="enrichment-llm"),
    pytest.param("APP-0001", "risk_scoring", id="risk-scoring"),
    pytest.param("APP-0001", "recommendation", id="recommendation"),
]


def _rejected(case_id: str, agent: str) -> CaseRecord:
    case, _, _ = _run(case_id, f"{agent}:request_rejected:{case_id}:always")
    return case


@pytest.mark.parametrize(("case_id", "agent"), REJECTIONS)
def test_escalation_rejected_request_refers(case_id: str, agent: str):
    case = _rejected(case_id, agent)

    assert (case.decision.outcome if case.decision else None) is Outcome.REFER


@pytest.mark.parametrize(("case_id", "agent"), REJECTIONS)
def test_escalation_rejected_request_leads_with_its_code(case_id: str, agent: str):
    case = _rejected(case_id, agent)

    assert [code.value for code in _codes(case)[:1]] == [
        f"ESCALATED_{agent.upper()}_REQUEST_REJECTED"
    ]


@pytest.mark.parametrize(("case_id", "agent"), REJECTIONS)
def test_escalation_rejected_request_is_tried_once(case_id: str, agent: str):
    case = _rejected(case_id, agent)

    assert [error.attempts for error in case.errors] == [1]


# ---------- APP-0007: risk scoring times out on every attempt ----------
def test_app_0007_refers_with_the_risk_scoring_timeout():
    case, _, _ = _run("APP-0007", APP_0007_FAULT)

    assert _codes(case)[:1] == [ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT]


def test_app_0007_checklist_says_which_step_to_finish():
    case, _, _ = _run("APP-0007", APP_0007_FAULT)

    assert "The risk scoring step failed after retries (timeout); complete it manually." in (
        _checklist(case)
    )


def test_app_0007_referral_lists_the_completed_steps():
    _, repository, _ = _run("APP-0007", APP_0007_FAULT)

    assert repository.list_referrals()[0].completed_steps == ["intake", "enrichment", "eligibility"]


def test_app_0007_referral_lists_the_missing_result():
    _, repository, _ = _run("APP-0007", APP_0007_FAULT)

    assert "risk_scoring result" in repository.list_referrals()[0].missing_data


def test_app_0007_keeps_every_result_produced_before_the_failure():
    case, _, _ = _run("APP-0007", APP_0007_FAULT)

    assert (
        case.applicant is not None,
        case.enrichment is not None,
        case.eligibility is not None,
    ) == (
        True,
        True,
        True,
    )


def test_app_0007_never_asks_the_reasoning_model_for_a_rationale():
    # No fallback: a different model must not quietly write the decision.
    _, _, llm = _run("APP-0007", APP_0007_FAULT)

    assert RationaleDraft not in llm.schemas


def test_app_0007_trace_ends_with_the_escalation_step(finished_spans: Spans):
    _run("APP-0007", APP_0007_FAULT)

    assert [record["step"] for record in _records(finished_spans, "APP-0007")] == [
        "intake",
        "enrichment",
        "eligibility",
        "risk_assessment",
        "escalation",
    ]


def test_app_0007_trace_shows_three_failed_risk_attempts(finished_spans: Spans):
    _run("APP-0007", APP_0007_FAULT)

    assert len(_named(finished_spans, "risk_scoring.attempt")) == 3


def test_app_0007_trace_marks_risk_scoring_as_an_error(finished_spans: Spans):
    _run("APP-0007", APP_0007_FAULT)

    risk = _step(finished_spans, "APP-0007", "risk_assessment")

    assert (risk["status"], risk["error_type"]) == ("error", "timeout")


def test_app_0007_escalation_node_span_holds_the_escalation_record(finished_spans: Spans):
    _run("APP-0007", APP_0007_FAULT)

    assert _parent_names(finished_spans, "escalate_to_human") == ["escalation"]


# ---------- the case budget ----------
def test_escalation_budget_exceeded_keeps_the_cause_first():
    case = _over_budget("APP-0001", "risk_scoring:timeout:APP-0001:always")

    assert _codes(case)[:2] == [
        ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT,
        ReasonCode.BUDGET_EXCEEDED,
    ]


def test_escalation_budget_exceeded_lists_the_budget_checklist_item():
    case = _over_budget("APP-0001", "risk_scoring:timeout:APP-0001:always")

    assert (
        "The case ran out of its processing time budget; re-run it or finish the remaining steps."
        in _checklist(case)
    )


# ---------- a recovered agent is not escalated ----------
def test_app_0008_recovers_without_escalating():
    _, repository, _ = _run("APP-0008", EXPECTED["APP-0008"]["fault"])

    assert repository.list_referrals() == []
