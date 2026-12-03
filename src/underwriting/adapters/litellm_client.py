"""The production LLMClient: Claude on Microsoft Foundry through the LiteLLM Router.

LiteLLM types stay inside this module: callers get ``LLMResult`` back and our own error types
(``TimeoutError``, ``RateLimitError``, ``ServerError``, ``LLMRequestError``) on failure.
"""

import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

import litellm
import openai
import yaml
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from litellm import exceptions as litellm_errors
from litellm.router import Router
from pydantic import BaseModel

from underwriting.ports.llm import LLMResult, LLMRole, Message
from underwriting.reliability.errors import LLMRequestError, RateLimitError, ServerError

API_KEY_VAR = "AZURE_AI_API_KEY"
API_BASE_VAR = "AZURE_AI_API_BASE"
NO_FALLBACK_ROLES = frozenset({"reasoning"})  # a different model must not make the decision


def load_routes(path: Path) -> dict[str, Any]:
    routes = yaml.safe_load(path.read_text())
    if not isinstance(routes, dict) or "model_list" not in routes:
        raise ValueError(f"{path} must define model_list")
    routes.setdefault("router_settings", {})
    return routes


def _require(environ: Mapping[str, str], name: str) -> str:
    value = environ.get(name, "").strip()
    if not value:
        raise ValueError(f"{name} is not set; copy .env.example to .env and fill it in")
    return value


def _turn_off_litellm_otel() -> None:
    # Spans come from langsmith's OTel mode; LiteLLM's own OTel callback would duplicate them.
    for callbacks in (litellm.callbacks, litellm.success_callback, litellm.failure_callback):
        while "otel" in callbacks:
            callbacks.remove("otel")


def build_router(routes: Mapping[str, Any], environ: Mapping[str, str] = os.environ) -> Router:
    settings = dict(routes.get("router_settings", {}))
    if settings.get("num_retries", 0) != 0:
        raise ValueError("num_retries must be 0: reliability/retry.py is the only retry layer")
    for fallback in settings.get("fallbacks", []):
        refused = NO_FALLBACK_ROLES & set(fallback)
        if refused:
            raise ValueError(f"no fallback is allowed for {', '.join(sorted(refused))}")

    credentials = {"api_key": _require(environ, API_KEY_VAR)}
    credentials["api_base"] = _require(environ, API_BASE_VAR)
    model_list = [
        {**entry, "litellm_params": {**entry["litellm_params"], **credentials}}
        for entry in routes["model_list"]
    ]
    _turn_off_litellm_otel()
    return Router(model_list=model_list, **{**settings, "num_retries": 0})


class _Completer(Protocol):
    """The slice of ``litellm.Router`` the client uses, so tests can pass a fake router."""

    def completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        response_format: type[BaseModel],
        timeout: float,
    ) -> Any: ...


def _translate(error: openai.APIError) -> Exception:
    message = str(error)
    if isinstance(error, litellm_errors.Timeout):  # checked first: it is also an APIConnectionError
        return TimeoutError(message)
    if isinstance(error, litellm_errors.RateLimitError):
        return RateLimitError(message)
    status_code = getattr(error, "status_code", None) or 500
    if status_code >= 500:
        return ServerError(status_code, message)
    return LLMRequestError(status_code, message)


def _litellm_cost(response: Any) -> float | None:
    """LiteLLM's own cost figure, kept for comparison; None when it cannot price the model."""
    reported = response._hidden_params.get("response_cost")
    if reported is not None:
        return float(reported)
    try:
        return float(litellm.completion_cost(completion_response=response))
    except Exception:
        return None


def _span_outputs(result: LLMResult[BaseModel] | None) -> dict[str, object]:
    # langsmith exports usage_metadata on an llm span as gen_ai.usage.* OTel attributes.
    if result is None:
        return {}  # the call raised: no output (usage was already recorded as metadata)
    return {
        "parsed": result.parsed.model_dump(mode="json"),
        "usage_metadata": {
            "input_tokens": result.tokens_in,
            "output_tokens": result.tokens_out,
            "total_tokens": result.tokens_in + result.tokens_out,
        },
    }


class LiteLLMClient:
    def __init__(
        self, router: _Completer, *, monotonic: Callable[[], float] = time.monotonic
    ) -> None:
        self._router = router
        self._monotonic = monotonic

    def complete[T: BaseModel](
        self,
        *,
        role: LLMRole,
        messages: list[Message],
        schema: type[T],
        timeout_s: float,
        prompt_version: str | None = None,
    ) -> LLMResult[T]:
        def call(messages: list[dict[str, str]]) -> LLMResult[T]:
            started = self._monotonic()
            try:
                response = self._router.completion(
                    model=role, messages=messages, response_format=schema, timeout=timeout_s
                )
            except openai.APIError as error:
                raise _translate(error) from error
            latency_ms = (self._monotonic() - started) * 1000

            tokens_in = response.usage.prompt_tokens
            tokens_out = response.usage.completion_tokens
            litellm_cost = _litellm_cost(response)
            run_tree = get_current_run_tree()
            if run_tree is not None:
                # Recorded before validation: a billed answer that fails validation has no
                # output, so its usage and cost survive only as metadata on this span.
                run_tree.metadata["ls_model_name"] = response.model  # → gen_ai.request.model
                run_tree.metadata["usage_metadata"] = {
                    "input_tokens": tokens_in,
                    "output_tokens": tokens_out,
                    "total_tokens": tokens_in + tokens_out,
                }
                run_tree.metadata["litellm_cost_usd"] = litellm_cost
            content = response.choices[0].message.content or ""
            return LLMResult[T](
                parsed=schema.model_validate_json(content),
                model=response.model,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                latency_ms=latency_ms,
                litellm_cost_usd=litellm_cost,
            )

        traced = traceable(
            name=f"llm.{role}",
            run_type="llm",
            metadata={"prompt_version": prompt_version},
            process_outputs=_span_outputs,
        )(call)
        return traced([message.model_dump() for message in messages])
