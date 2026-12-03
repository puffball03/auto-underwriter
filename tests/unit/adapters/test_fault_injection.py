from datetime import UTC, datetime

import pytest
from pydantic import BaseModel

from tests.fakes.clock import FakeClock, FakeSleeper
from tests.fakes.enrichment import FakeClaims, FakeMVR
from tests.fakes.llm import ExplodingLLMClient, SpyLLMClient, StubLLMClient
from underwriting.adapters.fault_injection import (
    Fault,
    FaultInjectingLLMClient,
    FaultInjectingLookup,
    FaultMode,
    FaultPlan,
    parse_faults,
)
from underwriting.domain.models import LicenseStatus, MVRRecord, Source
from underwriting.domain.reason_codes import Agent, FailureKind
from underwriting.ports.enrichment import ClaimsService, MVRService, ServiceError
from underwriting.ports.llm import LLMClient, LLMResult, Message
from underwriting.reliability.errors import (
    AgentFailed,
    LLMRequestError,
    RateLimitError,
    ServerError,
)
from underwriting.reliability.retry import CaseBudget, with_retry

START = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
FAULTED_CASE = "APP-0007"
OTHER_CASE = "APP-0001"
LICENSE = "D1234 56789 01234"
MVR = MVRRecord(license_number=LICENSE, license_status=LicenseStatus.VALID)
MESSAGES = [Message(role="user", content="Score this applicant.")]

# The demo's spec: APP-0007 times out on every attempt, APP-0008 on the first only.
DEMO_SPEC = "risk_scoring:timeout:APP-0007:always,risk_scoring:timeout:APP-0008:once"


class _Score(BaseModel):
    adjustment: float


SCORE = _Score(adjustment=0.01)


def _plan(spec: str) -> FaultPlan:
    return FaultPlan(parse_faults(spec))


def _llm(
    spec: str,
    *,
    case_id: str = FAULTED_CASE,
    agent: Agent = Agent.RISK_SCORING,
    inner: LLMClient | None = None,
) -> FaultInjectingLLMClient:
    return FaultInjectingLLMClient(
        inner or StubLLMClient({"reasoning": SCORE}),
        _plan(spec),
        agent=agent,
        case_id=case_id,
    )


def _complete(client: LLMClient) -> LLMResult[_Score]:
    return client.complete(role="reasoning", messages=MESSAGES, schema=_Score, timeout_s=8.0)


def _mvr(spec: str, *, case_id: str = FAULTED_CASE) -> FaultInjectingLookup[MVRRecord]:
    return FaultInjectingLookup(
        FakeMVR({LICENSE: MVR}), _plan(spec), source=Source.MVR, case_id=case_id
    )


def _score_with_retry(client: LLMClient) -> LLMResult[_Score]:
    clock = FakeClock(START)
    return with_retry(
        lambda _attempt: _complete(client),
        agent=Agent.RISK_SCORING,
        budget=CaseBudget(clock, started_at=clock.monotonic()),
        sleeper=FakeSleeper(clock),
    )


# ---------- parse_faults ----------
def test_parse_faults_reads_one_entry():
    assert parse_faults("risk_scoring:timeout:APP-0007:always") == [
        Fault(Agent.RISK_SCORING, FailureKind.TIMEOUT, "APP-0007", FaultMode.ALWAYS)
    ]


def test_parse_faults_reads_the_demo_spec():
    assert parse_faults(DEMO_SPEC) == [
        Fault(Agent.RISK_SCORING, FailureKind.TIMEOUT, "APP-0007", FaultMode.ALWAYS),
        Fault(Agent.RISK_SCORING, FailureKind.TIMEOUT, "APP-0008", FaultMode.ONCE),
    ]


def test_parse_faults_reads_an_enrichment_source_target():
    assert parse_faults("claims:service_error:APP-0004:always") == [
        Fault(Source.CLAIMS, FailureKind.SERVICE_ERROR, "APP-0004", FaultMode.ALWAYS)
    ]


def test_parse_faults_empty_spec_has_no_faults():
    assert parse_faults("") == []


def test_parse_faults_ignores_whitespace_and_trailing_commas():
    assert parse_faults(" intake:rate_limit:APP-0002:once , ") == [
        Fault(Agent.INTAKE, FailureKind.RATE_LIMIT, "APP-0002", FaultMode.ONCE)
    ]


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param("risk_scoring:timeout:APP-0007", id="too-few-parts"),
        pytest.param("risk_scoring:timeout:APP-0007:always:x", id="too-many-parts"),
        pytest.param("pricing:timeout:APP-0007:always", id="unknown-target"),
        pytest.param("risk_scoring:explode:APP-0007:always", id="unknown-error"),
        pytest.param("risk_scoring:timeout:APP-0007:sometimes", id="unknown-mode"),
        pytest.param("risk_scoring:timeout::always", id="blank-case-id"),
        pytest.param("risk_scoring:schema_invalid:APP-0007:always", id="schema-invalid"),
        pytest.param("risk_scoring:service_error:APP-0007:always", id="service-error-on-llm"),
        pytest.param("mvr:request_rejected:APP-0007:always", id="request-rejected-on-lookup"),
    ],
)
def test_parse_faults_rejects_malformed_entry(spec: str):
    with pytest.raises(ValueError, match="FAULT_INJECTION"):
        parse_faults(spec)


# ---------- FaultPlan ----------
def test_fault_plan_from_env_reads_fault_injection():
    plan = FaultPlan.from_env({"FAULT_INJECTION": "vin:timeout:APP-0005:once"})

    assert plan.faults == [Fault(Source.VIN, FailureKind.TIMEOUT, "APP-0005", FaultMode.ONCE)]


def test_fault_plan_from_env_without_variable_has_no_faults():
    assert FaultPlan.from_env({}).faults == []


def test_fault_plan_once_fault_is_shared_by_every_wrapper_on_the_plan():
    # A node may build a fresh wrapper per call; "once" must still mean once per case.
    plan = _plan("risk_scoring:timeout:APP-0008:once")
    stub = StubLLMClient({"reasoning": SCORE})
    first = FaultInjectingLLMClient(stub, plan, agent=Agent.RISK_SCORING, case_id="APP-0008")
    second = FaultInjectingLLMClient(stub, plan, agent=Agent.RISK_SCORING, case_id="APP-0008")
    with pytest.raises(TimeoutError):
        _complete(first)

    assert _complete(second).parsed == SCORE


# ---------- FaultInjectingLLMClient ----------
def test_fault_injecting_llm_satisfies_protocol():
    client: LLMClient = _llm("")

    assert isinstance(client, LLMClient)


def test_fault_injecting_llm_without_faults_passes_through():
    assert _complete(_llm("")).parsed == SCORE


@pytest.mark.parametrize(
    ("error", "raised"),
    [
        pytest.param("timeout", TimeoutError, id="timeout"),
        pytest.param("rate_limit", RateLimitError, id="429"),
        pytest.param("server_error", ServerError, id="5xx"),
        pytest.param("request_rejected", LLMRequestError, id="4xx-rejected"),
    ],
)
def test_fault_injecting_llm_raises_configured_error(error: str, raised: type[Exception]):
    client = _llm(f"risk_scoring:{error}:{FAULTED_CASE}:always")

    with pytest.raises(raised):
        _complete(client)


def test_fault_injecting_llm_injected_fault_never_reaches_inner_client():
    # Raising before the real call is what makes an injected timeout instant, not an 8s wait.
    client = _llm(
        f"risk_scoring:timeout:{FAULTED_CASE}:always",
        inner=ExplodingLLMClient("the injected timeout must not call the real model"),
    )

    with pytest.raises(TimeoutError):
        _complete(client)


def test_fault_injecting_llm_always_keeps_failing():
    client = _llm(f"risk_scoring:timeout:{FAULTED_CASE}:always")
    with pytest.raises(TimeoutError):
        _complete(client)

    with pytest.raises(TimeoutError):
        _complete(client)


def test_fault_injecting_llm_once_passes_on_second_call():
    client = _llm(f"risk_scoring:timeout:{FAULTED_CASE}:once")
    with pytest.raises(TimeoutError):
        _complete(client)

    assert _complete(client).parsed == SCORE


def test_fault_injecting_llm_other_case_is_untouched():
    client = _llm(f"risk_scoring:timeout:{FAULTED_CASE}:always", case_id=OTHER_CASE)

    assert _complete(client).parsed == SCORE


def test_fault_injecting_llm_other_agent_is_untouched():
    client = _llm(f"risk_scoring:timeout:{FAULTED_CASE}:always", agent=Agent.RECOMMENDATION)

    assert _complete(client).parsed == SCORE


def test_fault_injecting_llm_forwards_prompt_version():
    spy = SpyLLMClient({"reasoning": SCORE})
    client = _llm("", inner=spy)

    client.complete(
        role="reasoning",
        messages=MESSAGES,
        schema=_Score,
        timeout_s=8.0,
        prompt_version="risk_v1",
    )

    assert spy.calls[0].prompt_version == "risk_v1"


def test_fault_injecting_llm_injected_timeout_names_case_and_agent():
    client = _llm(f"risk_scoring:timeout:{FAULTED_CASE}:always")

    with pytest.raises(TimeoutError, match="injected timeout: risk_scoring on APP-0007"):
        _complete(client)


# ---------- FaultInjectingLookup ----------
def test_fault_injecting_lookup_satisfies_mvr_protocol():
    lookup: MVRService = _mvr("")

    assert isinstance(lookup, MVRService)


def test_fault_injecting_lookup_satisfies_claims_protocol():
    lookup: ClaimsService = FaultInjectingLookup(
        FakeClaims({}), _plan(""), source=Source.CLAIMS, case_id=FAULTED_CASE
    )

    assert isinstance(lookup, ClaimsService)


def test_fault_injecting_lookup_without_faults_passes_through():
    assert _mvr("").lookup(LICENSE) == MVR


def test_fault_injecting_lookup_raises_service_error():
    lookup = _mvr(f"mvr:service_error:{FAULTED_CASE}:always")

    with pytest.raises(ServiceError):
        lookup.lookup(LICENSE)


def test_fault_injecting_lookup_service_error_names_its_source():
    lookup = _mvr(f"mvr:service_error:{FAULTED_CASE}:always")

    with pytest.raises(ServiceError) as caught:
        lookup.lookup(LICENSE)

    assert caught.value.source == Source.MVR


def test_fault_injecting_lookup_raises_timeout():
    lookup = _mvr(f"mvr:timeout:{FAULTED_CASE}:always")

    with pytest.raises(TimeoutError):
        lookup.lookup(LICENSE)


def test_fault_injecting_lookup_injected_fault_never_reaches_inner_service():
    inner = FakeMVR({LICENSE: MVR})
    lookup = FaultInjectingLookup(
        inner,
        _plan(f"mvr:service_error:{FAULTED_CASE}:always"),
        source=Source.MVR,
        case_id=FAULTED_CASE,
    )

    with pytest.raises(ServiceError):
        lookup.lookup(LICENSE)

    assert inner.lookups == []


def test_fault_injecting_lookup_other_source_is_untouched():
    assert _mvr(f"claims:service_error:{FAULTED_CASE}:always").lookup(LICENSE) == MVR


def test_fault_injecting_lookup_once_passes_on_second_call():
    lookup = _mvr(f"mvr:service_error:{FAULTED_CASE}:once")
    with pytest.raises(ServiceError):
        lookup.lookup(LICENSE)

    assert lookup.lookup(LICENSE) == MVR


# ---------- with with_retry (the Part 5 demo cases) ----------
def test_timeout_once_recovers_on_second_attempt():
    # APP-0008: the first attempt times out, the retry succeeds.
    client = _llm(DEMO_SPEC, case_id="APP-0008")

    assert _score_with_retry(client).parsed == SCORE


def test_timeout_always_escalates_as_risk_scoring_timeout():
    # APP-0007: every attempt times out, so the agent fails with a timeout after 3 attempts.
    client = _llm(DEMO_SPEC, case_id="APP-0007")

    with pytest.raises(AgentFailed) as caught:
        _score_with_retry(client)

    assert (caught.value.error_type, caught.value.attempts) == (FailureKind.TIMEOUT, 3)
