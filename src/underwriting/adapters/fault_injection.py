"""Fault injection: break an agent's LLM call or an enrichment lookup on a chosen case.

Configured by ``FAULT_INJECTION``, a comma-separated list of ``target:error:case_id:mode``
entries, for example::

    risk_scoring:timeout:APP-0007:always,risk_scoring:timeout:APP-0008:once

A target is an agent (LLM faults) or an enrichment source (lookup faults). Injected faults raise
before the wrapped call, so an injected timeout is instant and the demo stays deterministic.
"""

import os
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel

from underwriting.domain.models import Source
from underwriting.domain.reason_codes import Agent, FailureKind
from underwriting.ports.enrichment import NotFound, ServiceError
from underwriting.ports.llm import LLMClient, LLMResult, LLMRole, Message
from underwriting.reliability.errors import LLMRequestError, RateLimitError, ServerError

ENV_VAR = "FAULT_INJECTION"
INJECTED_STATUS_CODE = 503
INJECTED_REJECTION_CODE = 404  # like Foundry's "deployment not found"

type FaultTarget = Agent | Source

_INJECTABLE = {
    FailureKind.TIMEOUT,
    FailureKind.RATE_LIMIT,
    FailureKind.SERVER_ERROR,
    FailureKind.SERVICE_ERROR,
    FailureKind.REQUEST_REJECTED,
}


class FaultMode(StrEnum):
    ALWAYS = "always"  # every call fails: retry then escalate
    ONCE = "once"  # the first call fails: retry then recover


@dataclass(frozen=True)
class Fault:
    target: FaultTarget
    error: FailureKind
    case_id: str
    mode: FaultMode


def _parse_target(value: str) -> FaultTarget:
    if value in Agent:
        return Agent(value)
    if value in Source:
        return Source(value)
    raise ValueError(f"unknown target {value!r}")


def _parse_entry(entry: str) -> Fault:
    parts = [part.strip() for part in entry.split(":")]
    if len(parts) != 4:
        raise ValueError("expected target:error:case_id:mode")
    target_value, error_value, case_id, mode_value = parts
    target = _parse_target(target_value)
    if error_value not in FailureKind or FailureKind(error_value) not in _INJECTABLE:
        raise ValueError(f"cannot inject error {error_value!r}")
    error = FailureKind(error_value)
    if error is FailureKind.SERVICE_ERROR and not isinstance(target, Source):
        raise ValueError("service_error applies only to mvr, claims or vin")
    if error is FailureKind.REQUEST_REJECTED and isinstance(target, Source):
        raise ValueError("request_rejected applies only to LLM agents")
    if not case_id:
        raise ValueError("case id is blank")
    if mode_value not in FaultMode:
        raise ValueError(f"unknown mode {mode_value!r}")
    return Fault(target, error, case_id, FaultMode(mode_value))


def parse_faults(spec: str) -> list[Fault]:
    """Parse a ``FAULT_INJECTION`` value; blank entries are ignored."""
    faults: list[Fault] = []
    for entry in spec.split(","):
        if not entry.strip():
            continue
        try:
            faults.append(_parse_entry(entry))
        except ValueError as error:
            raise ValueError(f"{ENV_VAR} entry {entry.strip()!r}: {error}") from None
    return faults


def _injected_error(fault: Fault) -> Exception:
    message = f"injected {fault.error}: {fault.target} on {fault.case_id}"
    match fault.error:
        case FailureKind.TIMEOUT:
            return TimeoutError(message)
        case FailureKind.RATE_LIMIT:
            return RateLimitError(message)
        case FailureKind.SERVER_ERROR:
            return ServerError(INJECTED_STATUS_CODE, message)
        case FailureKind.REQUEST_REJECTED:
            return LLMRequestError(INJECTED_REJECTION_CODE, message)
        case _:  # SERVICE_ERROR; parsing guarantees the target is a Source
            assert isinstance(fault.target, Source)
            return ServiceError(fault.target, message)


class FaultPlan:
    """The configured faults plus which ``once`` faults have fired, shared by every wrapper."""

    def __init__(self, faults: Iterable[Fault] = ()) -> None:
        self.faults = list(faults)
        self._fired: set[Fault] = set()
        self._lock = threading.Lock()  # enrichment lookups run on parallel threads

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ) -> "FaultPlan":
        return cls(parse_faults(environ.get(ENV_VAR, "")))

    def check(self, target: FaultTarget, case_id: str) -> None:
        """Raise the injected error if a fault for this target and case fires now."""
        with self._lock:
            for fault in self.faults:
                if fault.target != target or fault.case_id != case_id or fault in self._fired:
                    continue
                if fault.mode is FaultMode.ONCE:
                    self._fired.add(fault)
                raise _injected_error(fault)


class FaultInjectingLLMClient:
    """Wraps any LLMClient; built per agent and case, since ``complete`` knows neither."""

    def __init__(self, inner: LLMClient, plan: FaultPlan, *, agent: Agent, case_id: str) -> None:
        self._inner = inner
        self._plan = plan
        self._agent = agent
        self._case_id = case_id

    def complete[T: BaseModel](
        self,
        *,
        role: LLMRole,
        messages: list[Message],
        schema: type[T],
        timeout_s: float,
        prompt_version: str | None = None,
    ) -> LLMResult[T]:
        self._plan.check(self._agent, self._case_id)
        return self._inner.complete(
            role=role,
            messages=messages,
            schema=schema,
            timeout_s=timeout_s,
            prompt_version=prompt_version,
        )


class _LookupService[R](Protocol):
    def lookup(self, key: str, /) -> R | NotFound: ...


class FaultInjectingLookup[R]:
    """Wraps an MVR, claims or VIN service; built per source and case."""

    def __init__(
        self, inner: _LookupService[R], plan: FaultPlan, *, source: Source, case_id: str
    ) -> None:
        self._inner = inner
        self._plan = plan
        self._source = source
        self._case_id = case_id

    def lookup(self, key: str, /) -> R | NotFound:
        self._plan.check(self._source, self._case_id)
        return self._inner.lookup(key)
