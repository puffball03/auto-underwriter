"""LLM fakes: stub (canned output), spy (records calls) and exploding (must not be called)."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from pydantic import BaseModel

from underwriting.ports.llm import LLMResult, LLMRole, Message


class StubLLMClient:
    """Returns the canned parsed output for each role; fails the test on a wiring mistake."""

    def __init__(
        self,
        responses: Mapping[str, BaseModel],  # keyed by role; a typo fails at call time
        *,
        model: str = "stub-model",
        tokens_in: int = 0,
        tokens_out: int = 0,
        latency_ms: float = 0.0,
    ) -> None:
        self._responses = dict(responses)
        self._model = model
        self._tokens_in = tokens_in
        self._tokens_out = tokens_out
        self._latency_ms = latency_ms

    def complete[T: BaseModel](
        self,
        *,
        role: LLMRole,
        messages: list[Message],
        schema: type[T],
        timeout_s: float,
        prompt_version: str | None = None,
    ) -> LLMResult[T]:
        if role not in self._responses:
            raise AssertionError(f"StubLLMClient has no canned output for role {role!r}")
        response = self._responses[role]
        if not isinstance(response, schema):
            raise AssertionError(
                f"canned output for role {role!r} is {type(response).__name__}, "
                f"but the caller asked for {schema.__name__}"
            )
        return LLMResult[T](
            parsed=response,
            model=self._model,
            tokens_in=self._tokens_in,
            tokens_out=self._tokens_out,
            latency_ms=self._latency_ms,
        )


@dataclass(frozen=True)
class LLMCall:
    role: LLMRole
    messages: list[Message]
    schema: type[BaseModel]
    timeout_s: float
    prompt_version: str | None = None

    @property
    def prompt_text(self) -> str:
        """Every message's content, one per line, for prompt-content asserts."""
        return "\n".join(message.content for message in self.messages)


class SpyLLMClient:
    """A StubLLMClient that also records every call, in order."""

    def __init__(
        self,
        responses: Mapping[str, BaseModel],  # keyed by role; a typo fails at call time
        *,
        model: str = "stub-model",
        tokens_in: int = 0,
        tokens_out: int = 0,
        latency_ms: float = 0.0,
    ) -> None:
        self._stub = StubLLMClient(
            responses,
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
        )
        self.calls: list[LLMCall] = []

    def complete[T: BaseModel](
        self,
        *,
        role: LLMRole,
        messages: list[Message],
        schema: type[T],
        timeout_s: float,
        prompt_version: str | None = None,
    ) -> LLMResult[T]:
        self.calls.append(LLMCall(role, list(messages), schema, timeout_s, prompt_version))
        return self._stub.complete(
            role=role,
            messages=messages,
            schema=schema,
            timeout_s=timeout_s,
            prompt_version=prompt_version,
        )


class ExplodingLLMClient:
    """Fails the test if called, e.g. to prove risk scoring never runs on a deny."""

    def __init__(self, reason: str) -> None:
        self._reason = reason

    def complete[T: BaseModel](
        self,
        *,
        role: LLMRole,
        messages: list[Message],
        schema: type[T],
        timeout_s: float,
        prompt_version: str | None = None,
    ) -> LLMResult[T]:
        raise AssertionError(self._reason)


class SchemaStubLLMClient:
    """Returns canned output keyed by the requested schema, whatever the role.

    For graph tests, where intake and enrichment both use the extraction role with different
    schemas. Records each call's schema so a test can count model calls per agent.
    """

    def __init__(self, responses: Iterable[BaseModel]) -> None:
        self._responses = {type(response): response for response in responses}
        self.schemas: list[type[BaseModel]] = []

    def complete[T: BaseModel](
        self,
        *,
        role: LLMRole,
        messages: list[Message],
        schema: type[T],
        timeout_s: float,
        prompt_version: str | None = None,
    ) -> LLMResult[T]:
        self.schemas.append(schema)
        response = self._responses.get(schema)
        if not isinstance(response, schema):
            raise AssertionError(f"SchemaStubLLMClient has no canned {schema.__name__}")
        return LLMResult[T](
            parsed=response, model="stub-model", tokens_in=0, tokens_out=0, latency_ms=0.0
        )
