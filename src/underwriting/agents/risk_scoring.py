"""Risk scoring agent: code computes the base score; Sonnet may nudge it by at most +/-0.05.

The bound is checked here, not by the LLM adapter, so an out-of-bounds answer can take the path
the design requires: the first one fails validation (``with_retry`` gives it one schema repair),
and if the repair answer is still out of bounds it is clamped and flagged, costing confidence.
It never escalates. Any other schema problem (an unknown factor, say) follows the normal
repair-then-escalate path.

The node wraps this agent in ``with_retry`` and passes the ``Attempt`` through.
"""

import json
from datetime import date
from pathlib import Path

from pydantic import Field, field_validator

from underwriting.domain.models import (
    ADJUSTMENT_BOUND,
    Applicant,
    DomainModel,
    EligibilityResult,
    EnrichmentResult,
    GuardOutcome,
    NonBlank,
    Risk,
)
from underwriting.domain.scoring import (
    FACTOR_NAMES,
    PREFERRED_BELOW,
    STANDARD_BELOW,
    AdjustmentProposal,
    RiskInputs,
    TierConfig,
    base_score,
    clamp_adjustment,
    final_score,
    tier_for,
)
from underwriting.ports.llm import LLMClient, Message
from underwriting.reliability.retry import Attempt

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "prompts"
PROMPT_VERSION = "risk_v1"
PROMPT_FILE = PROMPTS_DIR / f"{PROMPT_VERSION}.md"
RISK_TIMEOUT_S = 8.0


class AdjustmentDraft(DomainModel):
    """The LLM's output schema. The bound is shown to the model but enforced by the agent."""

    adjustment: float = Field(
        json_schema_extra={"minimum": -ADJUSTMENT_BOUND, "maximum": ADJUSTMENT_BOUND}
    )
    factor: NonBlank
    rationale: NonBlank


class _CitedFactor(DomainModel):
    factor: NonBlank

    @field_validator("factor")
    @classmethod
    def _known(cls, factor: str) -> str:
        if factor not in FACTOR_NAMES:
            raise ValueError(f"factor must be one of {sorted(FACTOR_NAMES)}, got {factor!r}")
        return factor


class RiskScoringResult(DomainModel):
    risk: Risk
    factor: NonBlank  # the factor the adjustment relies on
    rationale: NonBlank
    confidence_deduction: float = Field(ge=0.0)  # 0.10 when the adjustment had to be clamped


def _inputs(
    applicant: Applicant,
    enrichment: EnrichmentResult,
    eligibility: EligibilityResult,
    application_date: date,
) -> RiskInputs:
    vehicle = enrichment.vehicle
    if vehicle is None:
        raise ValueError("risk scoring needs the vehicle record; route VIN not_found to refer")
    applicant_driver = applicant.drivers[0]
    return RiskInputs(
        points=eligibility.drivers[0].points,
        years_licensed=max(0, application_date.year - applicant_driver.year_first_licensed),
        annual_mileage=applicant.vehicle.annual_mileage,
        vehicle_value_usd=vehicle.value_usd,
        safety_rating=vehicle.safety_rating,
        non_at_fault_claims=sum(1 for claim in enrichment.claims if not claim.at_fault),
        garaging_zip=applicant.address.garaging_zip,
    )


def _messages(
    inputs: RiskInputs, base: float, contributions: dict[str, float], attempt: Attempt | None
) -> list[Message]:
    payload = {
        "base_score": round(base, 4),
        "contributions": {name: round(value, 4) for name, value in contributions.items()},
        "inputs": inputs.model_dump(mode="json"),
        "tier_cutoffs": {"preferred_below": PREFERRED_BELOW, "standard_below": STANDARD_BELOW},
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
                    f"adjustment must be between -{ADJUSTMENT_BOUND} and {ADJUSTMENT_BOUND}, "
                    f"and factor one of {sorted(FACTOR_NAMES)}."
                ),
            )
        )
    return messages


def risk_scoring_agent(
    applicant: Applicant,
    *,
    enrichment: EnrichmentResult,
    eligibility: EligibilityResult,
    application_date: date,
    config: TierConfig,
    llm: LLMClient,
    attempt: Attempt | None = None,
) -> RiskScoringResult:
    if eligibility.guard_outcome is GuardOutcome.DENY:
        raise ValueError("risk scoring never runs on a deny; route the case to recommendation")
    inputs = _inputs(applicant, enrichment, eligibility, application_date)
    breakdown = base_score(inputs, config)

    draft = llm.complete(
        role="reasoning",
        messages=_messages(inputs, breakdown.total, breakdown.contributions, attempt),
        schema=AdjustmentDraft,
        timeout_s=RISK_TIMEOUT_S,
        prompt_version=PROMPT_VERSION,
    ).parsed
    _CitedFactor(factor=draft.factor)  # raises ValidationError for an unknown factor

    if attempt is None or attempt.repair_of is None:
        # First answer out of bounds: raise, so with_retry gives it one schema repair.
        AdjustmentProposal.model_validate(draft.model_dump())
    # In bounds this is a no-op; on the repair attempt it clamps instead of escalating.
    clamped = clamp_adjustment(draft.adjustment)

    final = final_score(breakdown.total, clamped.adjustment)
    return RiskScoringResult(
        risk=Risk(
            base_score=breakdown.total,
            adjustment=clamped.adjustment,
            adjustment_clamped=clamped.adjustment_clamped,
            final_score=final,
            tier=tier_for(final),
            factors=breakdown.contributions,
        ),
        factor=draft.factor,
        rationale=draft.rationale,
        confidence_deduction=clamped.confidence_deduction,
    )
