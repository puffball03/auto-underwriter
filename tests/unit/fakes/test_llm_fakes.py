import pytest
from pydantic import BaseModel

from tests.fakes.llm import ExplodingLLMClient, SchemaStubLLMClient, SpyLLMClient, StubLLMClient
from underwriting.ports.llm import LLMClient, Message


class _Extraction(BaseModel):
    vin: str


class _Reasoning(BaseModel):
    adjustment: float


EXTRACTION = _Extraction(vin="1HGCV1F30LA000001")
REASONING = _Reasoning(adjustment=0.02)
RESPONSES = {"extraction": EXTRACTION, "reasoning": REASONING}

MESSAGES = [
    Message(role="system", content="You extract fields."),
    Message(role="user", content="VIN is 1HGCV1F30LA000001."),
]


# ---------- StubLLMClient ----------
def test_stub_llm_satisfies_protocol():
    client: LLMClient = StubLLMClient(RESPONSES)

    assert isinstance(client, LLMClient)


def test_stub_llm_returns_canned_output_for_role():
    client = StubLLMClient(RESPONSES)

    result = client.complete(role="reasoning", messages=MESSAGES, schema=_Reasoning, timeout_s=8.0)

    assert result.parsed == REASONING


def test_stub_llm_reports_configured_model():
    client = StubLLMClient(RESPONSES, model="azure_ai/claude-haiku-4-5")

    result = client.complete(
        role="extraction", messages=MESSAGES, schema=_Extraction, timeout_s=5.0
    )

    assert result.model == "azure_ai/claude-haiku-4-5"


def test_stub_llm_reports_configured_token_usage():
    client = StubLLMClient(RESPONSES, tokens_in=410, tokens_out=52)

    result = client.complete(
        role="extraction", messages=MESSAGES, schema=_Extraction, timeout_s=5.0
    )

    assert (result.tokens_in, result.tokens_out) == (410, 52)


def test_stub_llm_role_without_canned_output_fails_the_test():
    client = StubLLMClient({"extraction": EXTRACTION})

    with pytest.raises(AssertionError, match="reasoning"):
        client.complete(role="reasoning", messages=MESSAGES, schema=_Reasoning, timeout_s=8.0)


def test_stub_llm_canned_output_of_wrong_schema_fails_the_test():
    # A test wiring the wrong canned model should fail loudly, not pass an odd object along.
    client = StubLLMClient({"reasoning": EXTRACTION})

    with pytest.raises(AssertionError, match="_Reasoning"):
        client.complete(role="reasoning", messages=MESSAGES, schema=_Reasoning, timeout_s=8.0)


# ---------- SpyLLMClient ----------
def test_spy_llm_satisfies_protocol():
    client: LLMClient = SpyLLMClient(RESPONSES)

    assert isinstance(client, LLMClient)


def test_spy_llm_returns_canned_output():
    spy = SpyLLMClient(RESPONSES)

    result = spy.complete(role="extraction", messages=MESSAGES, schema=_Extraction, timeout_s=5.0)

    assert result.parsed == EXTRACTION


def test_spy_llm_records_role():
    spy = SpyLLMClient(RESPONSES)

    spy.complete(role="reasoning", messages=MESSAGES, schema=_Reasoning, timeout_s=8.0)

    assert spy.calls[0].role == "reasoning"


def test_spy_llm_records_messages():
    spy = SpyLLMClient(RESPONSES)

    spy.complete(role="extraction", messages=MESSAGES, schema=_Extraction, timeout_s=5.0)

    assert spy.calls[0].messages == MESSAGES


def test_spy_llm_records_schema():
    spy = SpyLLMClient(RESPONSES)

    spy.complete(role="extraction", messages=MESSAGES, schema=_Extraction, timeout_s=5.0)

    assert spy.calls[0].schema is _Extraction


def test_spy_llm_records_timeout():
    spy = SpyLLMClient(RESPONSES)

    spy.complete(role="reasoning", messages=MESSAGES, schema=_Reasoning, timeout_s=8.0)

    assert spy.calls[0].timeout_s == pytest.approx(8.0)


def test_spy_llm_records_prompt_version():
    spy = SpyLLMClient(RESPONSES)

    spy.complete(
        role="reasoning",
        messages=MESSAGES,
        schema=_Reasoning,
        timeout_s=8.0,
        prompt_version="risk_v1",
    )

    assert spy.calls[0].prompt_version == "risk_v1"


def test_spy_llm_prompt_version_defaults_to_none():
    spy = SpyLLMClient(RESPONSES)

    spy.complete(role="reasoning", messages=MESSAGES, schema=_Reasoning, timeout_s=8.0)

    assert spy.calls[0].prompt_version is None


def test_spy_llm_records_every_call_in_order():
    spy = SpyLLMClient(RESPONSES)

    spy.complete(role="extraction", messages=MESSAGES, schema=_Extraction, timeout_s=5.0)
    spy.complete(role="reasoning", messages=MESSAGES, schema=_Reasoning, timeout_s=8.0)

    assert [call.role for call in spy.calls] == ["extraction", "reasoning"]


def test_spy_llm_prompt_text_joins_message_contents():
    # Lets prompt-content asserts read one string, e.g. "guard outcome: deny" in the prompt.
    spy = SpyLLMClient(RESPONSES)

    spy.complete(role="extraction", messages=MESSAGES, schema=_Extraction, timeout_s=5.0)

    assert spy.calls[0].prompt_text == "You extract fields.\nVIN is 1HGCV1F30LA000001."


# ---------- ExplodingLLMClient ----------
def test_exploding_llm_satisfies_protocol():
    client: LLMClient = ExplodingLLMClient("unused")

    assert isinstance(client, LLMClient)


def test_exploding_llm_fails_the_test_with_its_reason():
    client = ExplodingLLMClient("risk scoring must not run on a deny")

    with pytest.raises(AssertionError, match="risk scoring must not run on a deny"):
        client.complete(role="reasoning", messages=MESSAGES, schema=_Reasoning, timeout_s=8.0)


# ---------- SchemaStubLLMClient ----------
def test_schema_stub_llm_satisfies_protocol():
    client: LLMClient = SchemaStubLLMClient([EXTRACTION])

    assert isinstance(client, LLMClient)


def test_schema_stub_llm_answers_by_schema_not_role():
    client = SchemaStubLLMClient([EXTRACTION, REASONING])

    result = client.complete(role="extraction", messages=MESSAGES, schema=_Reasoning, timeout_s=5.0)

    assert result.parsed == REASONING


def test_schema_stub_llm_missing_schema_fails_the_test():
    client = SchemaStubLLMClient([EXTRACTION])

    with pytest.raises(AssertionError, match="_Reasoning"):
        client.complete(role="reasoning", messages=MESSAGES, schema=_Reasoning, timeout_s=8.0)


def test_schema_stub_llm_records_each_requested_schema():
    client = SchemaStubLLMClient([EXTRACTION, REASONING])
    client.complete(role="extraction", messages=MESSAGES, schema=_Extraction, timeout_s=5.0)

    client.complete(role="reasoning", messages=MESSAGES, schema=_Reasoning, timeout_s=8.0)

    assert client.schemas == [_Extraction, _Reasoning]
