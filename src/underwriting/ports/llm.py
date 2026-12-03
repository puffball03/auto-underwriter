"""LLM port: agents ask for a logical role, never a provider or deployment name."""

from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from underwriting.domain.models import DomainModel, NonBlank

# Logical roles; config/llm_routes.yaml maps each to a Router model group.
LLMRole = Literal["extraction", "reasoning"]


class Message(DomainModel):
    role: Literal["system", "user", "assistant"]
    content: NonBlank


class LLMResult[T: BaseModel](DomainModel):
    parsed: T
    model: NonBlank  # the deployment that actually answered
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    # LiteLLM's own cost figure, kept for comparison; None when it cannot price the deployment.
    litellm_cost_usd: float | None = Field(default=None, ge=0.0)


@runtime_checkable
class LLMClient(Protocol):
    def complete[T: BaseModel](
        self,
        *,
        role: LLMRole,
        messages: list[Message],
        schema: type[T],
        timeout_s: float,
        prompt_version: str | None = None,
    ) -> LLMResult[T]:
        """Return output parsed into ``schema``.

        ``prompt_version`` (for example ``risk_v1``) labels the LLM span so a trace names the
        prompt that produced the answer.


        Raises TimeoutError, rate-limit and server errors, or pydantic.ValidationError when the
        output does not match ``schema``; the retry layer decides which of these to retry.
        """
        ...
