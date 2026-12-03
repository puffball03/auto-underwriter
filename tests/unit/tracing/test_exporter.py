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
from underwriting.reliability.retry import Attempt, CaseBudget, with_retry
from underwriting.tracing.cost import PricingTable
from underwriting.tracing.exporter import (
    COURSE_FIELDS,
    CaseCost,
    CourseFormatSpanExporter,
    format_usd_difference,
)
from underwriting.tracing.spans import agent_span

Spans = Callable[[], list[ReadableSpan]]
START = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
SONNET = "claude-sonnet-5-5"  # the name Foundry reports back, recorded as gen_ai.request.model
STATE_SLICE: dict[str, object] = {"case_id": "APP-0006", "eligibility_points": 4, "eligible": True}

# Round test prices ($2 in / $10 out per million), so expected costs can be checked by hand.
PRICES = PricingTable.model_validate(
    {
        "as_of": "2026-12-03",
        "source": "https://example.test/pricing",
        "models": {SONNET: {"input_per_mtok": 2.0, "output_per_mtok": 10.0}},
    }
)
# The same model, but prompts over 300 input tokens pay double: GOOD (410 in) is over the
# threshold and MALFORMED (100 in) is under it, so each call must be priced on its own.
TIERED_PRICES = PricingTable.model_validate(
    {
        "as_of": "2026-12-03",
        "source": "https://example.test/pricing",
        "models": {
            SONNET: {
                "input_per_mtok": 2.0,
                "output_per_mtok": 10.0,
                "long_context": {
                    "above_input_tokens": 300,
                    "input_per_mtok": 4.0,
                    "output_per_mtok": 20.0,
                },
            }
        },
    }
)
NOISY_PRICES = PricingTable.model_validate(
    {
        "as_of": "2026-12-03",
        "source": "https://example.test/pricing",
        "models": {SONNET: {"input_per_mtok": 1.1, "output_per_mtok": 3.3}},
    }
)
UNPRICED = PricingTable.model_validate(
    {"as_of": "2026-12-03", "source": "https://example.test/pricing", "models": {}}
)
# Recovered case: GOOD (410 in / 202 out) plus the billed MALFORMED attempt (100 in / 20 out).
RECOVERED_COST = (410 + 100) * 2e-6 + (202 + 20) * 10e-6
RECOVERED_LITELLM_COST = 0.0042 + 0.0006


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


def _injected_timeout_first[T](call: Callable[[Attempt], T]) -> Callable[[Attempt], T]:
    """Like FAULT_INJECTION's ``once`` mode: attempt 1 raises before any LLM call is made."""

    def run(attempt: Attempt) -> T:
        if attempt.number == 1:
            raise TimeoutError("injected timeout")
        return call(attempt)

    return run


def _risk_agent(
    case_id: str, *outcomes: ModelResponse | Exception, inject_first_timeout: bool = False
) -> None:
    """A stand-in risk scoring node: agent span → with_retry attempts → LiteLLM llm spans."""
    client = LiteLLMClient(_ScriptedRouter(*outcomes))
    clock = FakeClock(START)

    def call(_attempt: Attempt) -> object:
        return client.complete(
            role="reasoning",
            messages=[Message(role="user", content="score")],
            schema=_Score,
            timeout_s=8.0,
            prompt_version="risk_v1",
        )

    @agent_span("risk_scoring_agent", case_id=case_id)
    def node(state_slice: dict[str, object]) -> _RiskOut:
        with_retry(
            _injected_timeout_first(call) if inject_first_timeout else call,
            agent=Agent.RISK_SCORING,
            budget=CaseBudget(clock, started_at=clock.monotonic()),
            sleeper=FakeSleeper(clock),
        )
        return _RiskOut(tier="nonstandard", final_score=0.68)

    node(STATE_SLICE | {"case_id": case_id})


def _lookup(failures: int) -> Callable[[Attempt], str]:
    """A lookup that times out on its first ``failures`` attempts, then succeeds."""

    def run(attempt: Attempt) -> str:
        if attempt.number <= failures:
            raise TimeoutError("lookup timed out")
        return "found"

    return run


def _enrichment_without_llm(case_id: str, *failures: int) -> None:
    """Enrichment with nothing to map, as on APP-0001: one with_retry per lookup, no LLM call.

    ``failures`` gives, per lookup, how many timeouts it hits before succeeding.
    """
    clock = FakeClock(START)
    budget = CaseBudget(clock, started_at=clock.monotonic())

    @agent_span("enrichment_agent", case_id=case_id)
    def node(state_slice: dict[str, object]) -> dict[str, object]:
        for count in failures:
            with_retry(
                _lookup(count), agent=Agent.ENRICHMENT, budget=budget, sleeper=FakeSleeper(clock)
            )
        return {"lookups": len(failures)}

    node({"case_id": case_id})


def _enrichment_with_llm(case_id: str, *, inject_first_timeout: bool) -> None:
    """Enrichment that maps descriptions: three first-try lookups, then the LLM mapping call.

    Lookup and mapping attempts are all named enrichment.attempt, as in the real agent.
    """
    client = LiteLLMClient(_ScriptedRouter(GOOD))
    clock = FakeClock(START)
    budget = CaseBudget(clock, started_at=clock.monotonic())

    def call(_attempt: Attempt) -> object:
        return client.complete(
            role="extraction",
            messages=[Message(role="user", content="map")],
            schema=_Score,
            timeout_s=5.0,
        )

    @agent_span("enrichment_agent", case_id=case_id)
    def node(state_slice: dict[str, object]) -> dict[str, object]:
        for _ in range(3):
            with_retry(
                _lookup(0), agent=Agent.ENRICHMENT, budget=budget, sleeper=FakeSleeper(clock)
            )
        with_retry(
            _injected_timeout_first(call) if inject_first_timeout else call,
            agent=Agent.ENRICHMENT,
            budget=budget,
            sleeper=FakeSleeper(clock),
        )
        return {"mapped": True}

    node({"case_id": case_id})


def _attempt_lines(table: str) -> list[list[str]]:
    """The first four words of each per-attempt line: name, number, mark, error type."""
    return [line.split()[:4] for line in table.splitlines() if ".attempt " in line]


def _line(table: str, prefix: str) -> str:
    """The summary-table line that starts with ``prefix``."""
    return next(line for line in table.splitlines() if line.startswith(prefix))


def _line_after(table: str, prefix: str) -> str:
    """The summary-table line right after the one that starts with ``prefix``."""
    lines = table.splitlines()
    return lines[lines.index(_line(table, prefix)) + 1]


def _code_step(name: str, case_id: str, output: dict[str, object]) -> None:
    @agent_span(name, case_id=case_id)
    def node(state_slice: dict[str, object]) -> dict[str, object]:
        return output

    node({"case_id": case_id})


def _exporter(spans: Spans, pricing: PricingTable | None = PRICES) -> CourseFormatSpanExporter:
    exporter = CourseFormatSpanExporter(pricing=pricing)
    exporter.export(spans())
    return exporter


def _record(
    spans: Spans, case_id: str = "APP-0006", pricing: PricingTable | None = PRICES
) -> dict[str, Any]:
    records = _exporter(spans, pricing).records(case_id)
    assert len(records) == 1, f"expected one agent record, got {len(records)}"
    return records[0]


@pytest.fixture
def recovered(finished_spans: Spans) -> Spans:
    """APP-0008 style: a billed malformed answer, then a good one on the repair attempt."""
    _risk_agent("APP-0006", MALFORMED, GOOD)
    return finished_spans


@pytest.fixture
def injected_once(finished_spans: Spans) -> Spans:
    """APP-0008 live: an injected timeout (no LLM call) on attempt 1, a good answer on 2."""
    _risk_agent("APP-0006", GOOD, inject_first_timeout=True)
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
        "attempts",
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
    assert _record(recovered)["litellm_cost_usd"] == pytest.approx(RECOVERED_LITELLM_COST)


# ---------- our cost, from the pricing table ----------
def test_exporter_cost_usd_prices_every_attempt_including_the_failed_one(recovered: Spans):
    assert _record(recovered)["cost_usd"] == pytest.approx(RECOVERED_COST)


def test_exporter_prices_each_call_against_the_long_context_threshold_on_its_own(
    recovered: Spans,
):
    assert _record(recovered, pricing=TIERED_PRICES)["cost_usd"] == pytest.approx(
        410 * 4e-6 + 202 * 20e-6 + 100 * 2e-6 + 20 * 10e-6
    )


def test_exporter_rounds_cost_usd_to_ten_decimals(recovered: Spans):
    # At $1.10 / $3.30 the two calls' costs sum to 0.0012935999999999998 unrounded.
    cost = _record(recovered, pricing=NOISY_PRICES)["cost_usd"]

    assert cost == round(cost, 10)


def test_exporter_escalated_timeouts_cost_nothing(escalated: Spans):
    # A timed-out call returns no usage, so it is not billed.
    assert _record(escalated)["cost_usd"] == 0.0


def test_exporter_cost_usd_of_an_unpriced_model_is_none(recovered: Spans):
    assert _record(recovered, pricing=UNPRICED)["cost_usd"] is None


def test_exporter_without_a_pricing_table_leaves_cost_usd_none(recovered: Spans):
    assert _record(recovered, pricing=None)["cost_usd"] is None


def test_exporter_code_step_has_no_cost(finished_spans: Spans):
    _code_step("eligibility", "APP-0003", {"guard_outcome": "deny"})

    assert _record(finished_spans, "APP-0003")["cost_usd"] is None


# ---------- case cost ----------
def test_case_cost_sums_our_cost_over_every_step(recovered: Spans):
    _code_step("eligibility", "APP-0006", {"guard_outcome": "eligible"})

    assert _exporter(recovered).case_cost("APP-0006").cost_usd == pytest.approx(RECOVERED_COST)


def test_case_cost_sums_litellm_cost_over_every_step(recovered: Spans):
    _code_step("eligibility", "APP-0006", {"guard_outcome": "eligible"})

    assert _exporter(recovered).case_cost("APP-0006").litellm_cost_usd == pytest.approx(
        RECOVERED_LITELLM_COST
    )


def test_case_cost_difference_is_ours_minus_litellm(recovered: Spans):
    assert _exporter(recovered).case_cost("APP-0006").difference_usd == pytest.approx(
        RECOVERED_COST - RECOVERED_LITELLM_COST
    )


def test_case_cost_of_a_case_without_llm_calls_is_all_none(finished_spans: Spans):
    _code_step("eligibility", "APP-0003", {"guard_outcome": "deny"})

    assert _exporter(finished_spans).case_cost("APP-0003") == CaseCost(None, None, None)


def test_case_cost_difference_without_a_pricing_table_is_none(recovered: Spans):
    assert _exporter(recovered, pricing=None).case_cost("APP-0006").difference_usd is None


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


def test_exporter_three_lookups_without_an_llm_call_count_one_attempt(finished_spans: Spans):
    # Seen live on APP-0001: three parallel lookups, each on its first try, showed "3".
    _enrichment_without_llm("APP-0001", 0, 0, 0)

    assert _record(finished_spans, "APP-0001")["attempts_total"] == 1


def test_exporter_lookup_retried_once_counts_two_attempts(finished_spans: Spans):
    _enrichment_without_llm("APP-0001", 0, 1, 0)

    assert _record(finished_spans, "APP-0001")["attempts_total"] == 2


def test_exporter_lookup_retried_once_reports_attempt_two(finished_spans: Spans):
    # The highest attempt reached, even though a later lookup ended on its first try.
    _enrichment_without_llm("APP-0001", 0, 1, 0)

    assert _record(finished_spans, "APP-0001")["attempt"] == 2


# ---------- each attempt (Part 5 evidence) ----------
def test_exporter_lists_every_attempt_of_an_escalated_agent(escalated: Spans):
    assert [entry["attempt"] for entry in _record(escalated)["attempts"]] == [1, 2, 3]


def test_exporter_marks_every_timed_out_attempt_as_an_error(escalated: Spans):
    assert [entry["status"] for entry in _record(escalated)["attempts"]] == ["error"] * 3


def test_exporter_names_the_error_of_every_timed_out_attempt(escalated: Spans):
    assert [entry["error_type"] for entry in _record(escalated)["attempts"]] == ["timeout"] * 3


def test_exporter_marks_the_recovered_attempt_ok(recovered: Spans):
    assert [entry["status"] for entry in _record(recovered)["attempts"]] == ["error", "ok"]


def test_exporter_names_the_error_of_the_failed_attempt_only(recovered: Spans):
    assert [entry["error_type"] for entry in _record(recovered)["attempts"]] == [
        "schema_invalid",
        None,
    ]


def test_exporter_first_attempt_waited_no_backoff(escalated: Spans):
    assert _record(escalated)["attempts"][0]["backoff_ms"] == 0.0


def test_exporter_attempt_duration_is_milliseconds(escalated: Spans):
    assert isinstance(_record(escalated)["attempts"][0]["duration_ms"], float)


def test_exporter_lists_an_injected_timeout_before_the_recovered_attempt(injected_once: Spans):
    # Seen live on APP-0008: attempt 1 made no LLM call, so it was left out of the trace.
    assert [entry["attempt"] for entry in _record(injected_once)["attempts"]] == [1, 2]


def test_exporter_marks_the_injected_timeout_failed_and_the_recovery_ok(injected_once: Spans):
    assert [entry["status"] for entry in _record(injected_once)["attempts"]] == ["error", "ok"]


def test_exporter_enrichment_attempts_leave_out_its_lookups(finished_spans: Spans):
    _enrichment_with_llm("APP-0003", inject_first_timeout=True)

    assert [entry["attempt"] for entry in _record(finished_spans, "APP-0003")["attempts"]] == [
        1,
        2,
    ]


def test_exporter_enrichment_attempts_without_a_fault_are_the_llm_call_alone(
    finished_spans: Spans,
):
    _enrichment_with_llm("APP-0003", inject_first_timeout=False)

    assert [entry["attempt"] for entry in _record(finished_spans, "APP-0003")["attempts"]] == [1]


def test_exporter_code_step_lists_no_attempts(finished_spans: Spans):
    _code_step("eligibility", "APP-0003", {"guard_outcome": "deny"})

    assert _record(finished_spans, "APP-0003")["attempts"] == []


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


def test_summary_table_total_row_shows_our_case_cost(recovered: Spans):
    table = _exporter(recovered).summary_table("APP-0006")

    assert _line(table, "total").split()[-2] == f"{RECOVERED_COST:.6f}"


def test_summary_table_total_row_shows_litellms_case_cost(recovered: Spans):
    table = _exporter(recovered).summary_table("APP-0006")

    assert _line(table, "total").split()[-1] == f"{RECOVERED_LITELLM_COST:.6f}"


def test_summary_table_shows_the_cost_difference(recovered: Spans):
    table = _exporter(recovered).summary_table("APP-0006")

    assert _line(table, "difference") == (
        f"difference (ours - litellm): {RECOVERED_COST - RECOVERED_LITELLM_COST:+.6f}"
    )


@pytest.mark.parametrize(
    ("difference", "expected"),
    [(-1e-19, "+0.000000"), (1e-19, "+0.000000"), (-0.00156, "-0.001560"), (None, "-")],
    ids=["noise-below-zero", "noise-above-zero", "real-negative", "unknown"],
)
def test_format_usd_difference(difference: float | None, expected: str):
    # Seen live on APP-0005: float noise in equal totals printed as "-0.000000".
    assert format_usd_difference(difference) == expected


def test_summary_table_names_the_pricing_date(recovered: Spans):
    assert "pricing as of 2026-12-03" in _exporter(recovered).summary_table("APP-0006")


def test_summary_table_shows_step_costs_to_six_decimals(recovered: Spans):
    # A Haiku call costs about $0.0005: four decimals would round the difference away.
    table = _exporter(recovered).summary_table("APP-0006")

    assert _line(table, "risk_assessment").split()[-2] == f"{RECOVERED_COST:.6f}"


def test_summary_table_shows_each_failed_attempt_of_an_escalated_step(escalated: Spans):
    table = _exporter(escalated).summary_table("APP-0006")

    assert _attempt_lines(table) == [
        ["risk_scoring.attempt", "1", "✗", "timeout"],
        ["risk_scoring.attempt", "2", "✗", "timeout"],
        ["risk_scoring.attempt", "3", "✗", "timeout"],
    ]


def test_summary_table_shows_the_failed_then_recovered_attempt(recovered: Spans):
    table = _exporter(recovered).summary_table("APP-0006")

    assert _attempt_lines(table) == [
        ["risk_scoring.attempt", "1", "✗", "schema_invalid"],
        ["risk_scoring.attempt", "2", "✓", "ok"],
    ]


def test_summary_table_shows_the_injected_timeout_then_the_recovery(injected_once: Spans):
    table = _exporter(injected_once).summary_table("APP-0006")

    assert _attempt_lines(table) == [
        ["risk_scoring.attempt", "1", "✗", "timeout"],
        ["risk_scoring.attempt", "2", "✓", "ok"],
    ]


def test_summary_table_lists_attempts_right_under_their_step(recovered: Spans):
    table = _exporter(recovered).summary_table("APP-0006")

    assert _line_after(table, "risk_assessment").split()[0] == "risk_scoring.attempt"


def test_summary_table_lists_no_attempts_for_steps_that_succeeded_first_time(
    finished_spans: Spans,
):
    _enrichment_without_llm("APP-0001", 0, 0, 0)
    _code_step("eligibility", "APP-0001", {"guard_outcome": "eligible"})

    assert _attempt_lines(_exporter(finished_spans).summary_table("APP-0001")) == []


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
