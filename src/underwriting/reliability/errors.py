"""Errors the retry layer understands, and the failure it raises when retries run out.

Adapters translate provider errors into these (LiteLLM's 429 into ``RateLimitError``, its 5xx
into ``ServerError``), so provider types never reach agents or the retry layer.
"""

from underwriting.domain.reason_codes import Agent, FailureKind, ReasonCode


class RateLimitError(Exception):
    """The provider answered 429."""


class ServerError(Exception):
    """The provider answered 5xx."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"server error {status_code}: {message}")
        self.status_code = status_code


class LLMRequestError(Exception):
    """The provider rejected the request itself (4xx other than 429); retrying cannot help."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"request rejected {status_code}: {message}")
        self.status_code = status_code


class AgentFailed(Exception):
    """An agent call failed for good; the node adapter turns this into an escalation.

    ``error_type`` and ``last_error`` are None only when the case budget was already spent
    before the first attempt, so there is no agent error to report.
    """

    def __init__(
        self,
        agent: Agent,
        error_type: FailureKind | None,
        *,
        attempts: int,
        last_error: Exception | None,
        budget_exceeded: bool,
    ) -> None:
        cause = error_type or "case budget exceeded"
        super().__init__(f"{agent} failed after {attempts} attempts: {cause}")
        self.agent = agent
        self.error_type = error_type
        self.attempts = attempts
        self.last_error = last_error
        self.budget_exceeded = budget_exceeded

    @property
    def reason_codes(self) -> list[ReasonCode]:
        """The agent's own error first, so the cause is never hidden behind the budget."""
        codes: list[ReasonCode] = []
        if self.error_type is not None:
            codes.append(ReasonCode.escalated(self.agent, self.error_type))
        if self.budget_exceeded:
            codes.append(ReasonCode.BUDGET_EXCEEDED)
        return codes
