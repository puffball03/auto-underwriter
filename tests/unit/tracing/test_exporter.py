"""Course-format exporter: one record per agent span, built from the span tree beneath it.

The spans here are real: an agent span (``agent_span``), ``with_retry`` attempt spans and
``LiteLLMClient`` llm spans, produced with a fake router and collected by the suite's in-memory
exporter, so the record mapping is tested against what langsmith actually emits.
"""

import json
import re
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from litellm import ModelResponse
from litellm import exceptions as litellm_errors
from litellm.types.utils import Choices, Usage
from litellm.types.utils import Message as LiteLLMMessage
from opentelemetry.sdk.trace import ReadableSpan
from pydantic import BaseModel

from tests.fakes.clock import FakeClock, FakeSleeper
from underwriting.adapters.litellm_client import LiteLLMClient
from underwriting.domain.reason_codes import Agent
from underwriting.ports.llm import Message
from underwriting.reliability.errors import AgentFailed
from underwriting.reliability.retry import CaseBudget, with_retry
from underwriting.tracing.exporter import COURSE_FIELDS, CourseFormatSpanExporter
from underwriting.tracing.spans import agent_span

Spans = Callable[[], list[ReadableSpan]]
START = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
SONNET = "azure_ai/claude-sonnet-4-5"
STATE_SLICE: dict[str, object] = {"case_id": "APP-0006", "eligibility_points": 4, "eligible": True}


class _Score(BaseModel):
    adjustment: float


class _RiskOut(BaseModel):
    tier: str
    final_score: float


def _response(content: str, *, tokens_in: int, tokens_out: int, cost: float) -> ModelResponse:
    response = ModelResponse(
        model=SONNET,
        choices=[
            Choices(
                message=LiteLLMMessage(content=content, role="assistant"),
                index=0,
                finish_reason="stop",
            )
        ],
        usage=Usage(
            prompt_tokens=tokens_in,
            completion_tokens=tokens_out,
            total_tokens=tokens_in + tokens_out,
        ),
    )
    response._hidden_params["response_cost"] = cost
    return response


GOOD = _response('{"adjustment": 0.01}', tokens_in=410, tokens_out=202, cost=0.0042)
# A billed answer that fails validation: its tokens still count toward the agent's total.
MALFORMED = _response('{"adjustment": "high"}', tokens_in=100, tokens_out=20, cost=0.0006)
TIMEOUT = litellm_errors.Timeout(message="slow", model=SONNET, llm_provider="azure_ai")


class _ScriptedRouter:
    def __init__(self, *outcomes: ModelResponse | Exception) -> None:
        self._outcomes: Iterator[ModelResponse | Exception] = iter(outcomes)

    def completion(self, **_kwargs: Any) -> ModelResponse:
        outcome = next(self._outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _risk_agent(case_id: str, *outcomes: ModelResponse | Exception) -> None:
    """A stand-in risk scoring node: agent span → with_retry attempts → LiteLLM llm spans."""
    client = LiteLLMClient(_ScriptedRouter(*outcomes))
    clock = FakeClock(START)

    @agent_span("risk_scoring_agent", case_id=case_id)
    def node(state_slice: dict[str, object]) -> _RiskOut:
        with_retry(
            lambda _attempt: client.complete(
                role="reasoning",
                messages=[Message(role="user", content="score")],
                schema=_Score,
                timeout_s=8.0,
                prompt_version="risk_v1",
            ),
            agent=Agent.RISK_SCORING,
            budget=CaseBudget(clock, started_at=clock.monotonic()),
            sleeper=FakeSleeper(clock),
        )
        return _RiskOut(tier="nonstandard", final_score=0.68)

    node(STATE_SLICE | {"case_id": case_id})


def _code_step(name: str, case_id: str, output: dict[str, object]) -> None:
    @agent_span(name, case_id=case_id)
    def node(state_slice: dict[str, object]) -> dict[str, object]:
        return output

    node({"case_id": case_id})


def _exporter(spans: Spans) -> CourseFormatSpanExporter:
    exporter = CourseFormatSpanExporter()
    exporter.export(spans())
    return exporter


def _record(spans: Spans, case_id: str = "APP-0006") -> dict[str, Any]:
    records = _exporter(spans).records(case_id)
    assert len(records) == 1, f"expected one agent record, got {len(records)}"
    return records[0]


@pytest.fixture
def recovered(finished_spans: Spans) -> Spans:
    """APP-0008 style: a billed malformed answer, then a good one on the repair attempt."""
    _risk_agent("APP-0006", MALFORMED, GOOD)
    return finished_spans


@pytest.fixture
def escalated(finished_spans: Spans) -> Spans:
    """APP-0007 style: every attempt times out and the agent fails."""
    with pytest.raises(AgentFailed):
        _risk_agent("APP-0006", TIMEOUT, TIMEOUT, TIMEOUT)
    return finished_spans


# ---------- shape ----------
def test_exporter_makes_one_record_per_agent_span(recovered: Spans):
    assert len(_exporter(recovered).records("APP-0006")) == 1


def test_exporter_keeps_the_seven_course_fields_first_and_in_order(recovered: Spans):
    assert list(_record(recovered))[:7] == list(COURSE_FIELDS)


def test_exporter_course_fields_are_the_courses_seven():
    assert COURSE_FIELDS == (
        "step",
        "agent",
        "input",
        "output",
        "duration_ms",
        "tokens_used",
        "timestamp",
    )


def test_exporter_adds_the_audit_fields(recovered: Spans):
    assert set(_record(recovered)) >= {
        "trace_id",
        "span_id",
        "parent_span_id",
        "case_id",
        "attempt",
        "attempts_total",
        "status",
        "error_type",
        "model",
        "tokens_in",
        "tokens_out",
        "cost_usd",
        "litellm_cost_usd",
        "prompt_version",
    }


def test_exporter_names_the_step(recovered: Spans):
    assert _record(recovered)["step"] == "risk_assessment"


def test_exporter_names_the_agent(recovered: Spans):
    assert _record(recovered)["agent"] == "risk_scoring_agent"


def test_exporter_input_is_the_state_slice_the_agent_read(recovered: Spans):
    assert _record(recovered)["input"] == STATE_SLICE


def test_exporter_output_is_the_typed_result(recovered: Spans):
    assert _record(recovered)["output"] == {"tier": "nonstandard", "final_score": 0.68}


def test_exporter_duration_is_milliseconds(recovered: Spans):
    assert isinstance(_record(recovered)["duration_ms"], float)


def test_exporter_timestamp_is_utc_iso(recovered: Spans):
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z", _record(recovered)["timestamp"])


def test_exporter_carries_the_case_id(recovered: Spans):
    assert _record(recovered)["case_id"] == "APP-0006"


def test_exporter_ids_are_hex(recovered: Spans):
    record = _record(recovered)

    assert re.fullmatch(r"[0-9a-f]{32}:[0-9a-f]{16}", f"{record['trace_id']}:{record['span_id']}")


def test_exporter_root_agent_span_has_no_parent(recovered: Spans):
    assert _record(recovered)["parent_span_id"] is None


# ---------- tokens and cost sum every attempt ----------
def test_exporter_tokens_in_include_the_failed_attempt(recovered: Spans):
    assert _record(recovered)["tokens_in"] == 410 + 100


def test_exporter_tokens_out_include_the_failed_attempt(recovered: Spans):
    assert _record(recovered)["tokens_out"] == 202 + 20


def test_exporter_tokens_used_is_in_plus_out(recovered: Spans):
    assert _record(recovered)["tokens_used"] == 510 + 222


def test_exporter_litellm_cost_includes_the_failed_attempt(recovered: Spans):
    assert _record(recovered)["litellm_cost_usd"] == pytest.approx(0.0042 + 0.0006)


def test_exporter_cost_usd_waits_for_the_pricing_table(recovered: Spans):
    # Our own cost from config/pricing.yaml arrives with UW-23.
    assert _record(recovered)["cost_usd"] is None


def test_exporter_records_the_model_that_answered(recovered: Spans):
    assert _record(recovered)["model"] == SONNET


def test_exporter_records_the_prompt_version(recovered: Spans):
    assert _record(recovered)["prompt_version"] == "risk_v1"


# ---------- attempts and status ----------
def test_exporter_counts_every_attempt(recovered: Spans):
    assert _record(recovered)["attempts_total"] == 2


def test_exporter_attempt_is_the_final_attempt_number(recovered: Spans):
    assert _record(recovered)["attempt"] == 2


def test_exporter_recovered_agent_is_ok(recovered: Spans):
    assert _record(recovered)["status"] == "ok"


def test_exporter_recovered_agent_has_no_error_type(recovered: Spans):
    assert _record(recovered)["error_type"] is None


def test_exporter_escalated_agent_is_an_error(escalated: Spans):
    assert _record(escalated)["status"] == "error"


def test_exporter_escalated_agent_reports_the_last_error_type(escalated: Spans):
    assert _record(escalated)["error_type"] == "timeout"


def test_exporter_escalated_agent_counts_three_attempts(escalated: Spans):
    assert _record(escalated)["attempts_total"] == 3


def test_exporter_step_whose_last_attempt_failed_is_an_error(finished_spans: Spans):
    # Seen live: the agent span can end OK while its final attempt failed (the node caught the
    # AgentFailed). The record must still say the step failed.
    client = LiteLLMClient(_ScriptedRouter(TIMEOUT, TIMEOUT, TIMEOUT))
    clock = FakeClock(START)

    @agent_span("risk_scoring_agent", case_id="APP-0006")
    def node(state_slice: dict[str, object]) -> dict[str, object]:
        try:
            with_retry(
                lambda _attempt: client.complete(
                    role="reasoning",
                    messages=[Message(role="user", content="score")],
                    schema=_Score,
                    timeout_s=8.0,
                ),
                agent=Agent.RISK_SCORING,
                budget=CaseBudget(clock, started_at=clock.monotonic()),
                sleeper=FakeSleeper(clock),
            )
        except AgentFailed:
            return {"escalated": True}
        return {"escalated": False}

    node(STATE_SLICE)

    assert _record(finished_spans)["status"] == "error"


# ---------- non-LLM steps ----------
def test_exporter_code_step_uses_no_tokens(finished_spans: Spans):
    _code_step("eligibility", "APP-0003", {"guard_outcome": "deny"})

    assert _record(finished_spans, "APP-0003")["tokens_used"] == 0


def test_exporter_code_step_has_no_model(finished_spans: Spans):
    _code_step("eligibility", "APP-0003", {"guard_outcome": "deny"})

    assert _record(finished_spans, "APP-0003")["model"] is None


def test_exporter_code_step_is_one_attempt(finished_spans: Spans):
    _code_step("eligibility", "APP-0003", {"guard_outcome": "deny"})

    assert _record(finished_spans, "APP-0003")["attempts_total"] == 1


def test_exporter_ignores_spans_that_are_not_agent_steps(finished_spans: Spans):
    _code_step("some_helper", "APP-0003", {"x": 1})

    assert _exporter(finished_spans).records("APP-0003") == []


def test_exporter_keeps_cases_apart(finished_spans: Spans):
    _code_step("eligibility", "APP-0001", {"guard_outcome": "eligible"})
    _code_step("eligibility", "APP-0002", {"guard_outcome": "deny"})

    assert [record["case_id"] for record in _exporter(finished_spans).records("APP-0002")] == [
        "APP-0002"
    ]


def test_exporter_orders_records_by_start_time(finished_spans: Spans):
    _code_step("intake_agent", "APP-0001", {})
    _code_step("enrichment_agent", "APP-0001", {})
    _code_step("eligibility", "APP-0001", {})

    assert [record["step"] for record in _exporter(finished_spans).records("APP-0001")] == [
        "intake",
        "enrichment",
        "eligibility",
    ]


# ---------- writing and the summary table ----------
def test_exporter_writes_one_jsonl_line_per_record(recovered: Spans, tmp_path: Path):
    exporter = _exporter(recovered)

    path = exporter.write("APP-0006", tmp_path)

    assert [json.loads(line) for line in path.read_text().splitlines()] == exporter.records(
        "APP-0006"
    )


def test_exporter_writes_to_a_file_named_after_the_case(recovered: Spans, tmp_path: Path):
    assert _exporter(recovered).write("APP-0006", tmp_path) == tmp_path / "APP-0006.jsonl"


def test_summary_table_lists_each_step(finished_spans: Spans):
    _code_step("intake_agent", "APP-0001", {})
    _code_step("eligibility", "APP-0001", {"guard_outcome": "eligible"})

    table = _exporter(finished_spans).summary_table("APP-0001")

    assert ("intake" in table, "eligibility" in table) == (True, True)


def test_summary_table_marks_risk_scoring_not_run_on_a_deny(finished_spans: Spans):
    _code_step("eligibility", "APP-0002", {"guard_outcome": "deny"})
    _code_step("recommendation_agent", "APP-0002", {"decision": {"outcome": "deny"}})

    assert "risk_scoring: not run (deny)" in _exporter(finished_spans).summary_table("APP-0002")


def test_summary_table_has_no_not_run_row_when_risk_scoring_ran(recovered: Spans):
    assert "not run" not in _exporter(recovered).summary_table("APP-0006")


def test_summary_table_never_invents_a_risk_record_on_a_deny(finished_spans: Spans):
    _code_step("eligibility", "APP-0002", {"guard_outcome": "deny"})
    _code_step("recommendation_agent", "APP-0002", {"decision": {"outcome": "deny"}})

    steps = [record["step"] for record in _exporter(finished_spans).records("APP-0002")]

    assert steps == ["eligibility", "recommendation"]


# ---------- agent_span ----------
def test_agent_span_is_named_after_the_agent(finished_spans: Spans):
    _code_step("intake_agent", "APP-0001", {})

    assert [span.name for span in finished_spans()] == ["intake_agent"]


def test_agent_span_tags_the_case_id(finished_spans: Spans):
    _code_step("intake_agent", "APP-0009", {})

    assert (finished_spans()[0].attributes or {}).get("langsmith.metadata.case_id") == "APP-0009"
