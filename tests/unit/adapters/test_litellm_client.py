from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import litellm
import openai
import pytest
from litellm import ModelResponse
from litellm import exceptions as litellm_errors
from litellm.router import Router
from litellm.types.utils import Choices, Usage
from litellm.types.utils import Message as LiteLLMMessage
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import StatusCode
from pydantic import BaseModel, ValidationError

from underwriting.adapters.litellm_client import LiteLLMClient, build_router, load_routes
from underwriting.ports.llm import LLMClient, LLMResult, Message
from underwriting.reliability.errors import LLMRequestError, RateLimitError, ServerError

ROUTES_FILE = Path(__file__).parents[3] / "config" / "llm_routes.yaml"
ENV = {"AZURE_AI_API_KEY": "test-key", "AZURE_AI_API_BASE": "https://foundry.invalid"}
SONNET = "azure_ai/claude-sonnet-4-5"
MESSAGES = [
    Message(role="system", content="You adjust risk scores."),
    Message(role="user", content="Base score 0.21."),
]

Spans = Callable[[], list[ReadableSpan]]


class _Score(BaseModel):
    adjustment: float


def _response(
    content: str | None = '{"adjustment": 0.02}',
    *,
    model: str = SONNET,
    prompt_tokens: int = 410,
    completion_tokens: int = 202,
    response_cost: float | None = 0.0042,
) -> ModelResponse:
    """What litellm returns: a ModelResponse whose cost rides in ``_hidden_params``."""
    response = ModelResponse(
        model=model,
        choices=[
            Choices(
                message=LiteLLMMessage(content=content, role="assistant"),
                index=0,
                finish_reason="stop",
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )
    if response_cost is not None:
        response._hidden_params["response_cost"] = response_cost
    return response


class _FakeRouter:
    """Stands in for the litellm Router: records each call and plays one outcome."""

    def __init__(self, outcome: ModelResponse | Exception) -> None:
        self._outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def completion(self, **kwargs: Any) -> ModelResponse:
        self.calls.append(kwargs)
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


def _ticks(*readings: float) -> Callable[[], float]:
    clock: Iterator[float] = iter(readings)
    return lambda: next(clock)


def _client(
    outcome: ModelResponse | Exception | None = None,
    *,
    monotonic: Callable[[], float] | None = None,
) -> tuple[LiteLLMClient, _FakeRouter]:
    router = _FakeRouter(_response() if outcome is None else outcome)
    return LiteLLMClient(router, monotonic=monotonic or _ticks(10.0, 10.25)), router


def _complete(client: LLMClient, *, prompt_version: str | None = "risk_v1") -> LLMResult[_Score]:
    return client.complete(
        role="reasoning",
        messages=MESSAGES,
        schema=_Score,
        timeout_s=8.0,
        prompt_version=prompt_version,
    )


def _litellm_error(kind: type[Exception]) -> Exception:
    return kind(message="injected", model=SONNET, llm_provider="azure_ai")  # type: ignore[call-arg]


def _attribute(spans: list[ReadableSpan], key: str) -> list[object]:
    return [(span.attributes or {}).get(key) for span in spans]


def _deployment_params(router: Router, index: int = 0) -> dict[str, Any]:
    return cast(dict[str, Any], router.registry().all()[index])["litellm_params"]


def _routes_with(**router_settings: object) -> dict[str, Any]:
    routes = load_routes(ROUTES_FILE)
    return {**routes, "router_settings": {**routes["router_settings"], **router_settings}}


def _mocked_routes(content: str) -> dict[str, Any]:
    # litellm's own mock_response short-circuits the HTTP call, so the real Router runs offline.
    routes = load_routes(ROUTES_FILE)
    return {
        **routes,
        "model_list": [
            {**entry, "litellm_params": {**entry["litellm_params"], "mock_response": content}}
            for entry in routes["model_list"]
        ],
    }


LITELLM_ERRORS = [
    pytest.param(litellm_errors.Timeout, TimeoutError, id="timeout"),
    pytest.param(litellm_errors.RateLimitError, RateLimitError, id="429"),
    pytest.param(litellm_errors.InternalServerError, ServerError, id="500"),
    pytest.param(litellm_errors.ServiceUnavailableError, ServerError, id="503"),
    pytest.param(litellm_errors.APIConnectionError, ServerError, id="connection"),
    pytest.param(litellm_errors.BadRequestError, LLMRequestError, id="400"),
    pytest.param(litellm_errors.AuthenticationError, LLMRequestError, id="401"),
]


# ---------- llm_routes.yaml ----------
def test_routes_extraction_uses_haiku():
    assert load_routes(ROUTES_FILE)["model_list"][0] == {
        "model_name": "extraction",
        "litellm_params": {"model": "azure_ai/claude-haiku-5-5"},  # the Foundry deployment name
    }


def test_routes_reasoning_uses_sonnet():
    assert load_routes(ROUTES_FILE)["model_list"][1] == {
        "model_name": "reasoning",
        "litellm_params": {"model": "azure_ai/claude-sonnet-5-5"},  # the Foundry deployment name
    }


def test_routes_turn_off_litellm_retries():
    # One retry layer, ours: a timeout costs 3 calls, not 9.
    assert load_routes(ROUTES_FILE)["router_settings"]["num_retries"] == 0


def test_routes_have_no_fallbacks():
    assert "fallbacks" not in load_routes(ROUTES_FILE)["router_settings"]


# ---------- build_router ----------
def test_build_router_serves_both_roles():
    assert set(build_router(load_routes(ROUTES_FILE), ENV).registry().names(kind="group_set")) == {
        "extraction",
        "reasoning",
    }


def test_build_router_keeps_retries_off():
    assert build_router(load_routes(ROUTES_FILE), ENV).num_retries == 0


def test_build_router_reads_api_key_from_env():
    router = build_router(load_routes(ROUTES_FILE), ENV)

    assert _deployment_params(router)["api_key"] == "test-key"


def test_build_router_reads_api_base_from_env():
    router = build_router(load_routes(ROUTES_FILE), ENV)

    assert _deployment_params(router)["api_base"] == "https://foundry.invalid"


@pytest.mark.parametrize(
    ("environ", "missing"),
    [
        pytest.param(
            {"AZURE_AI_API_BASE": "https://foundry.invalid"}, "AZURE_AI_API_KEY", id="key"
        ),
        pytest.param({"AZURE_AI_API_KEY": "test-key"}, "AZURE_AI_API_BASE", id="base"),
    ],
)
def test_build_router_missing_env_var_is_named(environ: dict[str, str], missing: str):
    with pytest.raises(ValueError, match=missing):
        build_router(load_routes(ROUTES_FILE), environ)


def test_build_router_rejects_litellm_retries():
    with pytest.raises(ValueError, match="num_retries"):
        build_router(_routes_with(num_retries=2), ENV)


def test_build_router_rejects_a_reasoning_fallback():
    # A different model must never quietly make the decision.
    with pytest.raises(ValueError, match="reasoning"):
        build_router(_routes_with(fallbacks=[{"reasoning": ["extraction"]}]), ENV)


def test_build_router_leaves_litellm_otel_callback_off():
    build_router(load_routes(ROUTES_FILE), ENV)

    assert "otel" not in [*litellm.callbacks, *litellm.success_callback, *litellm.failure_callback]


def test_real_router_with_mock_response_returns_parsed_output():
    client = LiteLLMClient(build_router(_mocked_routes('{"adjustment": -0.01}'), ENV))

    assert _complete(client).parsed == _Score(adjustment=-0.01)


# ---------- LiteLLMClient: request ----------
def test_litellm_client_satisfies_protocol():
    client: LLMClient = _client()[0]

    assert isinstance(client, LLMClient)


def test_litellm_client_asks_for_the_role_as_model_group():
    client, router = _client()

    _complete(client)

    assert router.calls[0]["model"] == "reasoning"


def test_litellm_client_passes_schema_as_response_format():
    client, router = _client()

    _complete(client)

    assert router.calls[0]["response_format"] is _Score


def test_litellm_client_passes_timeout():
    client, router = _client()

    _complete(client)

    assert router.calls[0]["timeout"] == pytest.approx(8.0)


def test_litellm_client_sends_messages_as_dicts():
    client, router = _client()

    _complete(client)

    assert router.calls[0]["messages"] == [
        {"role": "system", "content": "You adjust risk scores."},
        {"role": "user", "content": "Base score 0.21."},
    ]


# ---------- LiteLLMClient: result ----------
def test_litellm_client_returns_our_result_type():
    assert isinstance(_complete(_client()[0]), LLMResult)


def test_litellm_client_revalidates_into_schema():
    assert _complete(_client()[0]).parsed == _Score(adjustment=0.02)


def test_litellm_client_maps_prompt_tokens():
    assert _complete(_client()[0]).tokens_in == 410


def test_litellm_client_maps_completion_tokens():
    assert _complete(_client()[0]).tokens_out == 202


def test_litellm_client_records_model_that_answered():
    client, _ = _client(_response(model="azure_ai/claude-sonnet-4-5-20250929"))

    assert _complete(client).model == "azure_ai/claude-sonnet-4-5-20250929"


def test_litellm_client_measures_latency_on_monotonic_clock():
    client, _ = _client(monotonic=_ticks(10.0, 10.25))

    assert _complete(client).latency_ms == pytest.approx(250.0)


def test_litellm_client_records_litellm_reported_cost():
    client, _ = _client(_response(response_cost=0.0042))

    assert _complete(client).litellm_cost_usd == pytest.approx(0.0042)


def test_litellm_client_falls_back_to_completion_cost():
    # No response_cost reported: litellm prices 410 in / 202 out from its Sonnet price map.
    client, _ = _client(_response(response_cost=None))

    assert _complete(client).litellm_cost_usd == pytest.approx(0.00426)


def test_litellm_client_unpriceable_deployment_has_no_litellm_cost():
    client, _ = _client(_response(model="azure_ai/our-custom-deployment", response_cost=None))

    assert _complete(client).litellm_cost_usd is None


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("not json", id="invalid-json"),
        pytest.param('{"adjustment": "high"}', id="wrong-type"),
        pytest.param(None, id="no-content"),
    ],
)
def test_litellm_client_output_not_matching_schema_raises_validation_error(content: str | None):
    client, _ = _client(_response(content))

    with pytest.raises(ValidationError):
        _complete(client)


# ---------- LiteLLMClient: errors ----------
@pytest.mark.parametrize(("litellm_error", "ours"), LITELLM_ERRORS)
def test_litellm_client_translates_error(litellm_error: type[Exception], ours: type[Exception]):
    client, _ = _client(_litellm_error(litellm_error))

    with pytest.raises(ours):
        _complete(client)


@pytest.mark.parametrize(("litellm_error", "ours"), LITELLM_ERRORS)
def test_litellm_client_error_is_not_a_litellm_type(
    litellm_error: type[Exception], ours: type[Exception]
):
    client, _ = _client(_litellm_error(litellm_error))

    with pytest.raises(ours) as caught:
        _complete(client)

    assert not isinstance(caught.value, openai.APIError)


def test_litellm_client_server_error_keeps_status_code():
    client, _ = _client(_litellm_error(litellm_errors.ServiceUnavailableError))

    with pytest.raises(ServerError) as caught:
        _complete(client)

    assert caught.value.status_code == 503


def test_litellm_client_request_error_keeps_status_code():
    client, _ = _client(_litellm_error(litellm_errors.AuthenticationError))

    with pytest.raises(LLMRequestError) as caught:
        _complete(client)

    assert caught.value.status_code == 401


# ---------- LiteLLMClient: llm span ----------
def test_litellm_client_call_is_one_llm_span(finished_spans: Spans):
    _complete(_client()[0])

    assert _attribute(finished_spans(), "langsmith.span.kind") == ["llm"]


def test_litellm_client_span_is_named_after_role(finished_spans: Spans):
    _complete(_client()[0])

    assert [span.name for span in finished_spans()] == ["llm.reasoning"]


def test_litellm_client_span_reports_input_tokens(finished_spans: Spans):
    _complete(_client()[0])

    assert _attribute(finished_spans(), "gen_ai.usage.input_tokens") == [410]


def test_litellm_client_span_reports_output_tokens(finished_spans: Spans):
    _complete(_client()[0])

    assert _attribute(finished_spans(), "gen_ai.usage.output_tokens") == [202]


def test_litellm_client_span_reports_model_that_answered(finished_spans: Spans):
    _complete(_client(_response(model="azure_ai/claude-sonnet-4-5-20250929"))[0])

    assert _attribute(finished_spans(), "gen_ai.request.model") == [
        "azure_ai/claude-sonnet-4-5-20250929"
    ]


def test_litellm_client_span_reports_prompt_version(finished_spans: Spans):
    _complete(_client()[0], prompt_version="risk_v1")

    assert _attribute(finished_spans(), "langsmith.metadata.prompt_version") == ["risk_v1"]


def test_litellm_client_span_reports_litellm_cost(finished_spans: Spans):
    _complete(_client(_response(response_cost=0.0042))[0])

    assert _attribute(finished_spans(), "langsmith.metadata.litellm_cost_usd") == [0.0042]


def test_litellm_client_failed_call_formats_no_outputs(caplog: pytest.LogCaptureFixture):
    # langsmith hands process_outputs None when the call raised; that must not log a failure.
    client, _ = _client(_litellm_error(litellm_errors.NotFoundError))

    with pytest.raises(LLMRequestError):
        _complete(client)

    assert "process_outputs failed" not in caplog.text


def test_litellm_client_failed_call_span_has_error_status(finished_spans: Spans):
    client, _ = _client(_litellm_error(litellm_errors.Timeout))
    with pytest.raises(TimeoutError):
        _complete(client)

    assert [span.status.status_code for span in finished_spans()] == [StatusCode.ERROR]
