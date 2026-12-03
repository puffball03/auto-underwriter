"""Case repository port: the shared state store (one ``cases`` row per case)."""

from typing import Protocol, runtime_checkable

from pydantic import AwareDatetime, Field

from underwriting.domain.models import CaseRecord, DomainModel, NonBlank, Outcome, Score, Tier
from underwriting.domain.reason_codes import ReasonCode


class Referral(DomainModel):
    """A row in the human review queue."""

    case_id: NonBlank
    reason_codes: list[ReasonCode] = Field(min_length=1)
    checklist: list[str] = Field(default_factory=list)
    completed_steps: list[str] = Field(default_factory=list)
    missing_data: list[str] = Field(default_factory=list)


class DecisionAudit(DomainModel):
    """One row per decision, so any outcome can be explained after the fact."""

    case_id: NonBlank
    outcome: Outcome
    tier: Tier | None = None
    risk_score: Score | None = None
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    model: NonBlank | None = None  # None when code wrote the decision (escalation)
    prompt_version: NonBlank | None = None
    decided_at: AwareDatetime


@runtime_checkable
class CaseRepository(Protocol):
    def save(self, case: CaseRecord) -> None:
        """Upsert the case's row; called by every node after its agent returns."""
        ...

    def enqueue_referral(self, referral: Referral) -> None: ...

    def record_decision(self, audit: DecisionAudit) -> None: ...

    # ---------- reads: the CLI, reviewers and contract tests ----------
    def get_case(self, case_id: str) -> CaseRecord | None: ...

    def list_cases(self) -> list[CaseRecord]:
        """Every case, in the order each was first saved."""
        ...

    def list_referrals(self) -> list[Referral]:
        """The review queue, oldest first."""
        ...

    def list_decisions(self) -> list[DecisionAudit]:
        """The audit trail, in the order decisions were recorded."""
        ...
