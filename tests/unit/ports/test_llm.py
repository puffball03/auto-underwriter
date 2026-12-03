from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from underwriting.ports.llm import LLMClient, LLMResult, LLMRole, Message


class _Answer(BaseModel):
    vin: str


ANSWER = _Answer(vin="1HGCV1F30LA000001")

RESULT_FIELDS: dict[str, Any] = {
    "parsed": ANSWER,
    "model": "azure_ai/claude-haiku-4-5",
    "tokens_in": 410,
    "tokens_out": 52,
    "latency_ms": 812.5,
}


class _StubLLM:
    """Smallest LLMClient: pyright checks this signature against the protocol in CI."""

    def complete[T: BaseModel](
        self,
        *,
        role: LLMRole,
        messages: list[Message],
        schema: type[T],
        timeout_s: float,
        prompt_version: str | None = None,
    ) -> LLMResult[T]:
        return LLMResult[T](
            parsed=schema.model_validate(ANSWER.model_dump()),
            model="stub",
            tokens_in=0,
            tokens_out=0,
            latency_ms=0.0,
        )


class _NotAnLLM:
    def reply(self) -> str:
        return "no complete() method"


# ---------- LLMResult ----------
def test_llm_result_keeps_parsed_output():
    assert LLMResult[_Answer](**RESULT_FIELDS).parsed.vin == "1HGCV1F30LA000001"


@pytest.mark.parametrize("field", ["tokens_in", "tokens_out", "latency_ms"])
def test_llm_result_negative_usage_is_rejected(field: str):
    with pytest.raises(ValidationError):
        LLMResult[_Answer](**{**RESULT_FIELDS, field: -1})


def test_llm_result_blank_model_is_rejected():
    # The model that actually answered is recorded on the trace and the audit row.
    with pytest.raises(ValidationError):
        LLMResult[_Answer](**{**RESULT_FIELDS, "model": ""})


def test_llm_result_litellm_cost_defaults_to_none():
    # None means LiteLLM could not price the deployment; our pricing.yaml figure is the truth.
    assert LLMResult[_Answer](**RESULT_FIELDS).litellm_cost_usd is None


# ---------- Message ----------
def test_message_unknown_role_is_rejected():
    with pytest.raises(ValidationError):
        Message.model_validate({"role": "tool", "content": "hi"})


def test_message_blank_content_is_rejected():
    with pytest.raises(ValidationError):
        Message(role="user", content="")


# ---------- LLMClient protocol ----------
def test_llm_client_stub_satisfies_protocol():
    client: LLMClient = _StubLLM()

    assert isinstance(client, LLMClient)


def test_llm_client_object_without_complete_does_not_satisfy_protocol():
    assert not isinstance(_NotAnLLM(), LLMClient)


def test_llm_client_stub_returns_requested_schema():
    client: LLMClient = _StubLLM()

    result = client.complete(
        role="extraction",
        messages=[Message(role="user", content="Extract the VIN.")],
        schema=_Answer,
        timeout_s=5.0,
    )

    assert isinstance(result.parsed, _Answer)
