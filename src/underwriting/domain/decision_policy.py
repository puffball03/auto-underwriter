"""Decision policy: the deterministic code that picks every outcome.

Precedence, first match wins, and every applicable reason code is kept on the result:

1. Missing required field, any escalation, or MVR / VIN not found: refer (the data behind any
   decision cannot be trusted).
2. Ineligible per the eligibility gate: deny.
3. Any remaining refer trigger: refer.
4. Otherwise: approve.

No LLM output is an input here; the recommendation agent only explains the result.
"""

from collections.abc import Iterable

from pydantic import Field

from underwriting.domain.models import (
    DomainModel,
    DrivingEvent,
    EligibilityResult,
    GuardOutcome,
    Outcome,
    Risk,
    Score,
    Source,
    Tier,
)
from underwriting.domain.reason_codes import ReasonCode
from underwriting.domain.scoring import PREFERRED_BELOW, STANDARD_BELOW

# ---------- confidence ----------
MISSING_OPTIONAL_DEDUCTION = 0.15
CLAIMS_GAP_DEDUCTION = 0.20  # per claims not_found or CLAIMS_UNAVAILABLE
DISCREPANCY_DEDUCTION = 0.25  # per unresolved discrepancy
CLAMPED_ADJUSTMENT_DEDUCTION = 0.10

# ---------- refer triggers ----------
REFER_BELOW_CONFIDENCE = 0.70
HIGH_VEHICLE_VALUE_OVER = 80_000
NEAR_CUTOFF_MARGIN = 0.03
NEAR_CUTOFF_POINTS = range(5, 7)  # 5 or 6 points: one more ticket from ineligible


class PolicyInputs(DomainModel):
    missing_required_fields: list[str] = Field(default_factory=list)
    missing_optional_fields: list[str] = Field(default_factory=list)
    escalations: list[ReasonCode] = Field(default_factory=list)  # ESCALATED_*, BUDGET_EXCEEDED
    not_found: frozenset[Source] = frozenset()
    claims_unavailable: bool = False
    eligibility: EligibilityResult | None = None
    discrepancies: list[DrivingEvent] = Field(default_factory=list)
    risk: Risk | None = None
    vehicle_value_usd: int | None = Field(default=None, ge=0)


class PolicyResult(DomainModel):
    outcome: Outcome
    tier: Tier | None
    risk_score: Score | None
    reason_codes: list[ReasonCode]
    confidence: Score


def confidence(inputs: PolicyInputs) -> float:
    claims_gaps = int(Source.CLAIMS in inputs.not_found) + int(inputs.claims_unavailable)
    clamped = inputs.risk is not None and inputs.risk.adjustment_clamped
    deduction = (
        MISSING_OPTIONAL_DEDUCTION * len(inputs.missing_optional_fields)
        + CLAIMS_GAP_DEDUCTION * claims_gaps
        + DISCREPANCY_DEDUCTION * len(inputs.discrepancies)
        + CLAMPED_ADJUSTMENT_DEDUCTION * int(clamped)
    )
    return max(0.0, 1.0 - deduction)


def decide(inputs: PolicyInputs) -> PolicyResult:
    case_confidence = confidence(inputs)
    untrusted_data = _untrusted_data_codes(inputs)
    eligibility_codes = inputs.eligibility.reason_codes if inputs.eligibility else []
    triggers = _trigger_codes(inputs, case_confidence)
    notes = [ReasonCode.CLAIMS_UNAVAILABLE] if inputs.claims_unavailable else []
    reason_codes = _unique([*untrusted_data, *eligibility_codes, *triggers, *notes])

    outcome = _outcome(inputs, untrusted_data, triggers)
    # Risk scoring never runs on a deny, so a deny never carries a tier or score.
    risk = None if outcome is Outcome.DENY else inputs.risk
    return PolicyResult(
        outcome=outcome,
        tier=risk.tier if risk else None,
        risk_score=risk.final_score if risk else None,
        reason_codes=reason_codes,
        confidence=case_confidence,
    )


def _outcome(
    inputs: PolicyInputs, untrusted_data: list[ReasonCode], triggers: list[ReasonCode]
) -> Outcome:
    if untrusted_data:
        return Outcome.REFER
    if inputs.eligibility is None:
        raise ValueError("eligibility is required unless the case refers for untrusted data")
    if inputs.eligibility.guard_outcome is GuardOutcome.DENY:
        return Outcome.DENY
    if inputs.eligibility.guard_outcome is GuardOutcome.REFER or triggers:
        return Outcome.REFER
    if inputs.risk is None:
        raise ValueError("an eligible case needs a risk result to be approved")
    return Outcome.APPROVE


def _untrusted_data_codes(inputs: PolicyInputs) -> list[ReasonCode]:
    codes: list[ReasonCode] = []
    if inputs.missing_required_fields:
        codes.append(ReasonCode.MISSING_REQUIRED_FIELD)
    codes.extend(inputs.escalations)
    if Source.MVR in inputs.not_found:
        codes.append(ReasonCode.MVR_NOT_FOUND)
    if Source.VIN in inputs.not_found:
        codes.append(ReasonCode.VIN_NOT_FOUND)
    return codes


def _trigger_codes(inputs: PolicyInputs, case_confidence: float) -> list[ReasonCode]:
    codes: list[ReasonCode] = []
    if inputs.discrepancies:
        codes.append(ReasonCode.MATERIAL_DISCREPANCY)
    if case_confidence < REFER_BELOW_CONFIDENCE:
        codes.append(ReasonCode.LOW_CONFIDENCE)
    if inputs.vehicle_value_usd is not None and inputs.vehicle_value_usd > HIGH_VEHICLE_VALUE_OVER:
        codes.append(ReasonCode.HIGH_VEHICLE_VALUE)
    if _near_tier_cutoff(inputs):
        codes.append(ReasonCode.NEAR_TIER_CUTOFF)
    return codes


def _near_tier_cutoff(inputs: PolicyInputs) -> bool:
    if inputs.risk is None or inputs.eligibility is None:
        return False
    applicant_points = inputs.eligibility.drivers[0].points
    score = inputs.risk.final_score
    near = any(
        abs(score - cutoff) <= NEAR_CUTOFF_MARGIN for cutoff in (PREFERRED_BELOW, STANDARD_BELOW)
    )
    return near and applicant_points in NEAR_CUTOFF_POINTS


def _unique(codes: Iterable[ReasonCode]) -> list[ReasonCode]:
    return list(dict.fromkeys(codes))
