"""Recommendation agent: code decides the outcome; Sonnet only explains it.

The decision policy fixes the outcome, tier, score, reason codes and confidence before the model
is called, and the reviewer checklist is built by code. The model's schema has no outcome field,
so nothing it writes can move a case: it supplies the rationale, and on a refer an optional
summary paragraph that sits above the checklist items without touching them.

The node wraps this agent in ``with_retry`` and passes the ``Attempt`` through.
"""

import json
from pathlib import Path

from pydantic import Field

from underwriting.domain.checklist import ReviewerChecklist, build_checklist
from underwriting.domain.decision_policy import PolicyInputs, PolicyResult, decide
from underwriting.domain.models import Decision, DomainModel, NonBlank, Outcome, Score
from underwriting.ports.llm import LLMClient, Message
from underwriting.reliability.retry import Attempt

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "prompts"
PROMPT_VERSION = "recommendation_v1"
PROMPT_FILE = PROMPTS_DIR / f"{PROMPT_VERSION}.md"
RECOMMENDATION_TIMEOUT_S = 8.0


class RationaleDraft(DomainModel):
    """The LLM's output schema: words only. There is deliberately no outcome field."""

    rationale: NonBlank
    reviewer_summary: str | None = None


class RecommendationResult(DomainModel):
    decision: Decision
    checklist: ReviewerChecklist | None = None  # refer only
    reviewer_summary: str | None = None  # refer only; shown above the checklist items
    confidence: Score = Field(description="from the decision policy")
    model: NonBlank  # the deployment that wrote the rationale, for the decision audit


def _messages(
    inputs: PolicyInputs,
    policy: PolicyResult,
    checklist: ReviewerChecklist | None,
    attempt: Attempt | None,
) -> list[Message]:
    payload = {
        "outcome": policy.outcome.value,
        "guard_outcome": (
            inputs.eligibility.guard_outcome.value if inputs.eligibility is not None else None
        ),
        "reason_codes": [code.value for code in policy.reason_codes],
        "tier": policy.tier.value if policy.tier is not None else None,
        "risk_score": policy.risk_score,
        "confidence": round(policy.confidence, 2),
        "discrepancies": [event.model_dump(mode="json") for event in inputs.discrepancies],
        "reviewer_checklist": checklist.items if checklist is not None else None,
    }
    messages = [
        Message(role="system", content=PROMPT_FILE.read_text().strip()),
        Message(role="user", content=json.dumps(payload, indent=2)),
    ]
    if attempt is not None and attempt.repair_of is not None:
        messages.append(
            Message(
                role="user",
                content=(
                    f"Your previous answer failed validation:\n{attempt.repair_of}\n"
                    "Return a non-empty rationale and, for a refer, an optional summary."
                ),
            )
        )
    return messages


def recommendation_agent(
    inputs: PolicyInputs,
    *,
    completed_steps: list[str],
    missing_data: list[str],
    llm: LLMClient,
    attempt: Attempt | None = None,
) -> RecommendationResult:
    policy = decide(inputs)  # the outcome is fixed here, before the model sees anything
    is_refer = policy.outcome is Outcome.REFER
    checklist = (
        build_checklist(
            reason_codes=policy.reason_codes,
            discrepancies=inputs.discrepancies,
            completed_steps=completed_steps,
            missing_data=missing_data,
        )
        if is_refer
        else None
    )

    answer = llm.complete(
        role="reasoning",
        messages=_messages(inputs, policy, checklist, attempt),
        schema=RationaleDraft,
        timeout_s=RECOMMENDATION_TIMEOUT_S,
        prompt_version=PROMPT_VERSION,
    )
    draft = answer.parsed

    rationale = draft.rationale
    note = inputs.eligibility.note if inputs.eligibility is not None else None
    if policy.outcome is Outcome.DENY and note:
        rationale = f"{rationale}\n\n{note}"  # the NJ PAIP pointer is code's, never optional

    return RecommendationResult(
        decision=Decision(
            outcome=policy.outcome,
            tier=policy.tier,
            risk_score=policy.risk_score,
            reason_codes=policy.reason_codes,
            rationale=rationale,
            reviewer_checklist=checklist.items if checklist is not None else [],
        ),
        checklist=checklist,
        reviewer_summary=draft.reviewer_summary if is_refer else None,
        confidence=policy.confidence,
        model=answer.model,
    )
