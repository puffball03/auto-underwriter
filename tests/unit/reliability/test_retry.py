from collections.abc import Callable
from datetime import UTC, datetime

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import StatusCode
from pydantic import BaseModel, ValidationError

from tests.fakes.clock import FakeClock, FakeSleeper
from underwriting.domain.models import Source
from underwriting.domain.reason_codes import Agent, FailureKind
from underwriting.ports.enrichment import NotFound, ServiceError
from underwriting.reliability.errors import (
    AgentFailed,
    LLMRequestError,
    RateLimitError,
    ServerError,
)
from underwriting.reliability.retry import (
    Attempt,
    CaseBudget,
    RetryPolicy,
    backoff_ceiling,
    full_jitter,
    with_retry,
)

START = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
NOT_FOUND = NotFound(source=Source.MVR, key="D1234-56789-01234")

Spans = Callable[[], list[ReadableSpan]]


class _Answer(BaseModel):
    value: int


def _validation_error() -> ValidationError:
    try:
        _Answer.model_validate({"value": "not a number"})
    except ValidationError as error:
        return error
    raise AssertionError("the model accepted invalid input")


class _ScriptedCall:
    """Plays its outcomes in order: an exception is raised, anything else is returned.

    Records the Attempt it was given each time, so tests can count calls and see repairs.
    """

    def __init__(self, *outcomes: object) -> None:
        self._outcomes = list(outcomes)
        self.attempts: list[Attempt] = []

    def __call__(self, attempt: Attempt) -> object:
        self.attempts.append(attempt)
        if not self._outcomes:
            raise AssertionError("with_retry called again after the script ran out")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _ceiling(ceiling: float) -> float:
    # Deterministic "jitter" that always picks the top of the window, exposing the backoff curve.
    return ceiling


def _run(
    call: _ScriptedCall,
    *,
    clock: FakeClock | None = None,
    sleeper: FakeSleeper | None = None,
    agent: Agent = Agent.RISK_SCORING,
    policy: RetryPolicy | None = None,
    jitter: Callable[[float], float] = _ceiling,
) -> object:
    clock = clock or FakeClock(START)
    return with_retry(
        call,
        agent=agent,
        budget=CaseBudget(clock, started_at=0.0),
        sleeper=sleeper or FakeSleeper(clock),
        policy=policy or RetryPolicy(),
        jitter=jitter,
    )


def _failure(
    call: _ScriptedCall,
    *,
    clock: FakeClock | None = None,
    sleeper: FakeSleeper | None = None,
    agent: Agent = Agent.RISK_SCORING,
    policy: RetryPolicy | None = None,
    jitter: Callable[[float], float] = _ceiling,
) -> AgentFailed:
    with pytest.raises(AgentFailed) as caught:
        _run(call, clock=clock, sleeper=sleeper, agent=agent, policy=policy, jitter=jitter)
    return caught.value


def _timeouts(count: int) -> list[TimeoutError]:
    return [TimeoutError(f"attempt {number} timed out") for number in range(1, count + 1)]


def _metadata(spans: list[ReadableSpan], key: str) -> list[object]:
    # langsmith exports traceable metadata as `langsmith.metadata.<key>` OTel attributes.
    return [(span.attributes or {}).get(f"langsmith.metadata.{key}") for span in spans]


TRANSIENT_ERRORS = [
    pytest.param(TimeoutError("llm took too long"), FailureKind.TIMEOUT, id="timeout"),
    pytest.param(RateLimitError("429 too many requests"), FailureKind.RATE_LIMIT, id="429"),
    pytest.param(ServerError(503, "unavailable"), FailureKind.SERVER_ERROR, id="5xx"),
    pytest.param(ServiceError(Source.MVR, "mvr down"), FailureKind.SERVICE_ERROR, id="service"),
]


# ---------- success ----------
def test_with_retry_success_first_try_returns_result():
    assert _run(_ScriptedCall("approved")) == "approved"


def test_with_retry_success_first_try_calls_once():
    call = _ScriptedCall("approved")

    _run(call)

    assert len(call.attempts) == 1


def test_with_retry_success_first_try_does_not_sleep():
    clock = FakeClock(START)
    sleeper = FakeSleeper(clock)

    _run(_ScriptedCall("approved"), clock=clock, sleeper=sleeper)

    assert sleeper.sleeps == []


def test_with_retry_not_found_result_is_returned_without_retry():
    # not_found is a valid business answer, not a failure, so it is never retried.
    call = _ScriptedCall(NOT_FOUND, NOT_FOUND)

    _run(call)

    assert len(call.attempts) == 1


def test_with_retry_first_attempt_is_numbered_one():
    call = _ScriptedCall("approved")

    _run(call)

    assert call.attempts[0].number == 1


def test_with_retry_first_attempt_is_not_a_repair():
    call = _ScriptedCall("approved")

    _run(call)

    assert call.attempts[0].repair_of is None


# ---------- transient errors ----------
@pytest.mark.parametrize(("error", "kind"), TRANSIENT_ERRORS)
def test_with_retry_transient_error_then_success_returns_result(
    error: Exception, kind: FailureKind
):
    assert _run(_ScriptedCall(error, "approved")) == "approved"


def test_with_retry_timeout_twice_then_success_returns_result():
    call = _ScriptedCall(TimeoutError("slow"), TimeoutError("slow"), "approved")

    assert _run(call) == "approved"


def test_with_retry_attempts_are_numbered_in_order():
    call = _ScriptedCall(TimeoutError("slow"), TimeoutError("slow"), "approved")

    _run(call)

    assert [attempt.number for attempt in call.attempts] == [1, 2, 3]


def test_with_retry_always_timing_out_stops_after_three_attempts():
    call = _ScriptedCall(TimeoutError("1"), TimeoutError("2"), TimeoutError("3"), "never")

    _failure(call)

    assert len(call.attempts) == 3


def test_with_retry_policy_max_attempts_limits_calls():
    call = _ScriptedCall(TimeoutError("1"), TimeoutError("2"), "never")

    _failure(call, policy=RetryPolicy(max_attempts=2))

    assert len(call.attempts) == 2


# ---------- exhausted ----------
@pytest.mark.parametrize(("error", "kind"), TRANSIENT_ERRORS)
def test_with_retry_exhausted_reports_error_type(error: Exception, kind: FailureKind):
    assert _failure(_ScriptedCall(error, error, error)).error_type == kind


def test_with_retry_exhausted_reports_agent():
    call = _ScriptedCall(TimeoutError("1"), TimeoutError("2"), TimeoutError("3"))

    assert _failure(call, agent=Agent.INTAKE).agent == Agent.INTAKE


def test_with_retry_exhausted_reports_three_attempts():
    call = _ScriptedCall(TimeoutError("1"), TimeoutError("2"), TimeoutError("3"))

    assert _failure(call).attempts == 3


def test_with_retry_exhausted_keeps_last_error():
    last = TimeoutError("third")
    call = _ScriptedCall(TimeoutError("first"), TimeoutError("second"), last)

    assert _failure(call).last_error is last


def test_with_retry_exhausted_within_budget_is_not_budget_exceeded():
    call = _ScriptedCall(TimeoutError("1"), TimeoutError("2"), TimeoutError("3"))

    assert _failure(call).budget_exceeded is False


def test_with_retry_mixed_errors_report_the_last_kind():
    call = _ScriptedCall(TimeoutError("1"), RateLimitError("2"), ServerError(502, "3"))

    assert _failure(call).error_type == FailureKind.SERVER_ERROR


# ---------- not retryable ----------
def test_with_retry_unexpected_error_propagates_unchanged():
    with pytest.raises(KeyError):
        _run(_ScriptedCall(KeyError("bug"), "never"))


def test_with_retry_unexpected_error_is_not_retried():
    call = _ScriptedCall(KeyError("bug"), "never")

    with pytest.raises(KeyError):
        _run(call)

    assert len(call.attempts) == 1


# ---------- rejected requests: fail at once, never retry ----------
def _rejected() -> LLMRequestError:
    return LLMRequestError(404, "The API deployment claude-haiku-4-5 does not exist.")


def test_with_retry_rejected_request_fails_the_agent():
    # Not retried, but still an agent failure, so the node escalates instead of crashing.
    assert _failure(_ScriptedCall(_rejected(), "never")).error_type == FailureKind(
        "request_rejected"
    )


def test_with_retry_rejected_request_is_not_retried():
    call = _ScriptedCall(_rejected(), "never")

    _failure(call)

    assert len(call.attempts) == 1


def test_with_retry_rejected_request_keeps_the_providers_error():
    rejected = _rejected()

    assert _failure(_ScriptedCall(rejected, "never")).last_error is rejected


def test_with_retry_rejected_request_does_not_back_off():
    clock = FakeClock(START)
    sleeper = FakeSleeper(clock)

    _failure(_ScriptedCall(_rejected(), "never"), clock=clock, sleeper=sleeper)

    assert sleeper.sleeps == []


# ---------- schema repair ----------
def test_with_retry_schema_invalid_once_then_success_returns_result():
    assert _run(_ScriptedCall(_validation_error(), "approved")) == "approved"


def test_with_retry_schema_repair_attempt_carries_validation_error():
    error = _validation_error()
    call = _ScriptedCall(error, "approved")

    _run(call)

    assert call.attempts[1].repair_of is error


def test_with_retry_schema_repair_does_not_back_off():
    clock = FakeClock(START)
    sleeper = FakeSleeper(clock)

    _run(_ScriptedCall(_validation_error(), "approved"), clock=clock, sleeper=sleeper)

    assert sleeper.sleeps == []


def test_with_retry_schema_invalid_twice_stops_after_two_attempts():
    call = _ScriptedCall(_validation_error(), _validation_error(), "never")

    _failure(call)

    assert len(call.attempts) == 2


def test_with_retry_schema_invalid_twice_reports_schema_invalid():
    call = _ScriptedCall(_validation_error(), _validation_error(), "never")

    assert _failure(call).error_type == FailureKind.SCHEMA_INVALID


def test_with_retry_schema_invalid_after_a_timeout_still_gets_its_repair():
    call = _ScriptedCall(TimeoutError("slow"), _validation_error(), "approved")

    assert _run(call) == "approved"


def test_with_retry_attempt_after_a_timeout_is_not_a_repair():
    call = _ScriptedCall(TimeoutError("slow"), "approved")

    _run(call)

    assert call.attempts[1].repair_of is None


# ---------- backoff ----------
@pytest.mark.parametrize(
    ("failed_attempt", "ceiling"),
    [
        pytest.param(1, 0.5, id="after-1st-base"),
        pytest.param(2, 1.0, id="after-2nd-doubles"),
        pytest.param(3, 2.0, id="after-3rd-doubles-again"),
        pytest.param(4, 4.0, id="after-4th-reaches-cap"),
        pytest.param(5, 4.0, id="after-5th-stays-capped"),
    ],
)
def test_backoff_ceiling_doubles_from_half_second_up_to_four(failed_attempt: int, ceiling: float):
    assert backoff_ceiling(failed_attempt, RetryPolicy()) == pytest.approx(ceiling)


def test_full_jitter_zero_ceiling_is_zero():
    assert full_jitter(0.0) == pytest.approx(0.0)


def test_full_jitter_stays_within_ceiling():
    assert 0.0 <= full_jitter(1.0) <= 1.0


def test_with_retry_exhausted_backs_off_half_then_one_second():
    clock = FakeClock(START)
    sleeper = FakeSleeper(clock)
    call = _ScriptedCall(TimeoutError("1"), TimeoutError("2"), TimeoutError("3"))

    _failure(call, clock=clock, sleeper=sleeper)

    assert sleeper.sleeps == pytest.approx([0.5, 1.0])


def test_with_retry_backoff_is_capped_at_four_seconds():
    clock = FakeClock(START)
    sleeper = FakeSleeper(clock)
    call = _ScriptedCall(*_timeouts(6))

    _failure(call, clock=clock, sleeper=sleeper, policy=RetryPolicy(max_attempts=6))

    assert sleeper.sleeps == pytest.approx([0.5, 1.0, 2.0, 4.0, 4.0])


def test_with_retry_sleeps_the_jittered_delay():
    clock = FakeClock(START)
    sleeper = FakeSleeper(clock)
    call = _ScriptedCall(TimeoutError("1"), TimeoutError("2"), TimeoutError("3"))

    _failure(call, clock=clock, sleeper=sleeper, jitter=lambda ceiling: ceiling / 4)

    assert sleeper.sleeps == pytest.approx([0.125, 0.25])


# ---------- case budget ----------
def test_case_budget_fresh_is_not_exhausted():
    clock = FakeClock(START)

    assert CaseBudget(clock, started_at=clock.monotonic()).exhausted is False


def test_case_budget_just_under_sixty_seconds_is_not_exhausted():
    clock = FakeClock(START)
    budget = CaseBudget(clock, started_at=clock.monotonic())

    clock.advance(59.9)

    assert budget.exhausted is False


def test_case_budget_at_sixty_seconds_is_exhausted():
    clock = FakeClock(START)
    budget = CaseBudget(clock, started_at=clock.monotonic())

    clock.advance(60.0)

    assert budget.exhausted is True


def test_with_retry_backoff_spends_case_budget():
    clock = FakeClock(START)
    call = _ScriptedCall(TimeoutError("1"), TimeoutError("2"), TimeoutError("3"))

    _failure(call, clock=clock)

    assert clock.monotonic() == pytest.approx(1.5)


def test_with_retry_budget_exhausted_keeps_last_error():
    # 59.6s already spent; the 0.5s backoff after the first timeout crosses 60s.
    clock = FakeClock(START)
    clock.advance(59.6)
    timeout = TimeoutError("risk scoring took too long")

    assert _failure(_ScriptedCall(timeout, "never"), clock=clock).last_error is timeout


def test_with_retry_budget_exhausted_keeps_last_error_type():
    clock = FakeClock(START)
    clock.advance(59.6)
    call = _ScriptedCall(TimeoutError("slow"), "never")

    assert _failure(call, clock=clock).error_type == FailureKind.TIMEOUT


def test_with_retry_budget_exhausted_is_budget_exceeded():
    clock = FakeClock(START)
    clock.advance(59.6)
    call = _ScriptedCall(TimeoutError("slow"), "never")

    assert _failure(call, clock=clock).budget_exceeded is True


def test_with_retry_budget_exhausted_stops_before_next_attempt():
    clock = FakeClock(START)
    clock.advance(59.6)
    call = _ScriptedCall(TimeoutError("slow"), "never")

    _failure(call, clock=clock)

    assert len(call.attempts) == 1


def test_with_retry_budget_spent_before_first_attempt_does_not_call():
    clock = FakeClock(START)
    clock.advance(60.0)
    call = _ScriptedCall("never")

    _failure(call, clock=clock)

    assert call.attempts == []


def test_with_retry_budget_spent_before_first_attempt_reports_zero_attempts():
    clock = FakeClock(START)
    clock.advance(60.0)

    assert _failure(_ScriptedCall("never"), clock=clock).attempts == 0


# ---------- attempt spans ----------
def test_with_retry_exhausted_leaves_three_attempt_spans(finished_spans: Spans):
    call = _ScriptedCall(TimeoutError("1"), TimeoutError("2"), TimeoutError("3"))

    _failure(call)

    assert [span.name for span in finished_spans()] == ["risk_scoring.attempt"] * 3


def test_with_retry_recover_on_second_leaves_two_attempt_spans(finished_spans: Spans):
    _run(_ScriptedCall(TimeoutError("slow"), "approved"))

    assert [span.name for span in finished_spans()] == ["risk_scoring.attempt"] * 2


def test_with_retry_attempt_span_is_named_after_agent(finished_spans: Spans):
    _run(_ScriptedCall("approved"), agent=Agent.INTAKE)

    assert [span.name for span in finished_spans()] == ["intake.attempt"]


def test_with_retry_attempt_spans_carry_attempt_number(finished_spans: Spans):
    call = _ScriptedCall(TimeoutError("1"), TimeoutError("2"), TimeoutError("3"))

    _failure(call)

    assert _metadata(finished_spans(), "retry.attempt") == [1, 2, 3]


def test_with_retry_attempt_spans_carry_backoff_before_each_attempt(finished_spans: Spans):
    call = _ScriptedCall(TimeoutError("1"), TimeoutError("2"), TimeoutError("3"))

    _failure(call)

    assert _metadata(finished_spans(), "retry.backoff_ms") == pytest.approx([0.0, 500.0, 1000.0])


def test_with_retry_failed_attempt_span_has_error_status(finished_spans: Spans):
    _run(_ScriptedCall(TimeoutError("slow"), "approved"))

    assert [span.status.status_code for span in finished_spans()] == [
        StatusCode.ERROR,
        StatusCode.OK,
    ]


def test_with_retry_attempt_spans_carry_error_type_only_on_failure(finished_spans: Spans):
    _run(_ScriptedCall(RateLimitError("429"), "approved"))

    assert _metadata(finished_spans(), "error_type") == ["rate_limit", None]


def test_with_retry_schema_repair_span_carries_schema_invalid(finished_spans: Spans):
    _run(_ScriptedCall(_validation_error(), "approved"))

    assert _metadata(finished_spans(), "error_type") == ["schema_invalid", None]
