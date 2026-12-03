"""``with_retry``: the only retry layer in the system.

LiteLLM and LangGraph retries are off, so one timeout costs 3 calls (not 9) and every attempt
shows up in the trace as its own ``<agent>.attempt`` span.
"""

import random
import time
from collections.abc import Callable
from dataclasses import dataclass

from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from pydantic import ValidationError

from underwriting.domain.reason_codes import Agent, FailureKind
from underwriting.ports.clock import Clock
from underwriting.ports.enrichment import ServiceError
from underwriting.reliability.errors import (
    AgentFailed,
    LLMRequestError,
    RateLimitError,
    ServerError,
)

CASE_BUDGET_S = 60.0


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.5
    max_delay_s: float = 4.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")


class CaseBudget:
    """The wall-clock budget one case shares across all its agents, on the monotonic clock."""

    def __init__(self, clock: Clock, *, started_at: float, limit_s: float = CASE_BUDGET_S) -> None:
        self._clock = clock
        self._started_at = started_at
        self._limit_s = limit_s

    @property
    def exhausted(self) -> bool:
        return self._clock.monotonic() - self._started_at >= self._limit_s


@dataclass(frozen=True)
class Attempt:
    """What the agent function is told about the call it is making."""

    number: int  # 1-based
    repair_of: ValidationError | None = None  # set on the schema-repair attempt


def backoff_ceiling(failed_attempt: int, policy: RetryPolicy) -> float:
    """Upper bound of the wait after the given failed attempt: base * 2^(n-1), capped."""
    return min(policy.max_delay_s, policy.base_delay_s * 2 ** (failed_attempt - 1))


def full_jitter(ceiling: float) -> float:
    """A uniform wait in [0, ceiling], so concurrent retries do not stampede together."""
    return random.uniform(0.0, ceiling)


def _classify(error: Exception) -> FailureKind | None:
    """The failure kind of an agent failure; None means a bug, which propagates unchanged."""
    if isinstance(error, TimeoutError):
        return FailureKind.TIMEOUT
    if isinstance(error, RateLimitError):
        return FailureKind.RATE_LIMIT
    if isinstance(error, ServerError):
        return FailureKind.SERVER_ERROR
    if isinstance(error, ServiceError):
        return FailureKind.SERVICE_ERROR
    if isinstance(error, ValidationError):
        return FailureKind.SCHEMA_INVALID
    if isinstance(error, LLMRequestError):
        return FailureKind.REQUEST_REJECTED  # never retried, but still escalated
    return None


def _no_payload(_: object) -> dict[str, object]:
    # Inputs and outputs belong on the agent span and the LLM span, not on every attempt.
    return {}


def _traced_attempt[T](
    fn: Callable[[Attempt], T], attempt: Attempt, *, agent: Agent, backoff_ms: float
) -> T:
    def run() -> T:
        try:
            return fn(attempt)
        except Exception as error:
            kind = _classify(error)
            run_tree = get_current_run_tree()
            if kind is not None and run_tree is not None:
                run_tree.metadata["error_type"] = str(kind)
            raise

    span = traceable(
        name=f"{agent}.attempt",
        run_type="chain",
        metadata={"retry.attempt": attempt.number, "retry.backoff_ms": backoff_ms},
        process_inputs=_no_payload,
        process_outputs=_no_payload,
    )(run)
    return span()


def with_retry[T](
    fn: Callable[[Attempt], T],
    *,
    agent: Agent,
    budget: CaseBudget,
    sleeper: Callable[[float], None] = time.sleep,
    policy: RetryPolicy = RetryPolicy(),
    jitter: Callable[[float], float] = full_jitter,
) -> T:
    """Call ``fn`` until it succeeds, retrying only transient failures.

    Raises ``AgentFailed`` when attempts or the case budget run out. Any error that is not
    retryable propagates unchanged after a single call.
    """
    last_error: Exception | None = None
    last_kind: FailureKind | None = None
    repair_of: ValidationError | None = None
    repaired = False
    backoff_ms = 0.0

    for number in range(1, policy.max_attempts + 1):
        if budget.exhausted:
            raise AgentFailed(
                agent,
                last_kind,
                attempts=number - 1,
                last_error=last_error,
                budget_exceeded=True,
            )
        attempt = Attempt(number=number, repair_of=repair_of)
        try:
            return _traced_attempt(fn, attempt, agent=agent, backoff_ms=backoff_ms)
        except Exception as error:
            kind = _classify(error)
            if kind is None:
                raise
            last_error, last_kind = error, kind

        repair_of = None
        # A request the provider rejects outright fails the same way every time: stop now.
        give_up = number == policy.max_attempts or last_kind is FailureKind.REQUEST_REJECTED
        if isinstance(last_error, ValidationError):
            give_up = give_up or repaired
            repaired = True
            repair_of = last_error
        if give_up:
            raise AgentFailed(
                agent, last_kind, attempts=number, last_error=last_error, budget_exceeded=False
            )

        if repair_of is not None:
            backoff_ms = 0.0  # a malformed answer is not load, so repair at once
        else:
            delay = jitter(backoff_ceiling(number, policy))
            sleeper(delay)
            backoff_ms = delay * 1000

    raise AssertionError("unreachable: the loop returns or raises on its last attempt")
