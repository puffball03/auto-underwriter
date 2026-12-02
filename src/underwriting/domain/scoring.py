"""Tier scoring: the deterministic base score, the bounded LLM adjustment and the tier.

Base score = weighted sum of six factors, each normalized to 0..1, with weights from
config/tier_weights.yaml. Sonnet may adjust it by at most +/-0.05; the final score is clamped to
[0, 1] and mapped to a tier.
"""

import math
from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import Field, model_validator

from underwriting.domain.eligibility import INELIGIBLE_AT_POINTS
from underwriting.domain.models import ADJUSTMENT_BOUND, DomainModel, NonBlank, Score, Tier, Zip

FACTOR_NAMES = frozenset({"points", "experience", "mileage", "vehicle", "claims", "territory"})

# Tier cutoffs: preferred under 0.30, standard 0.30 to under 0.60, nonstandard 0.60 and above.
PREFERRED_BELOW = 0.30
STANDARD_BELOW = 0.60

# Confidence lost when an out-of-bounds adjustment survives the repair retry and is clamped.
CLAMP_CONFIDENCE_DEDUCTION = 0.10

Bounded = Annotated[float, Field(ge=-ADJUSTMENT_BOUND, le=ADJUSTMENT_BOUND)]


# ---------- config ----------
class TerritoryBands(DomainModel):
    default: Score
    zip_prefix_scores: dict[str, Score] = Field(default_factory=dict)


class TierConfig(DomainModel):
    weights: dict[str, Annotated[float, Field(ge=0.0)]]
    territory: TerritoryBands

    @model_validator(mode="after")
    def _weights_cover_factors_and_sum_to_one(self) -> Self:
        missing = FACTOR_NAMES - self.weights.keys()
        unknown = self.weights.keys() - FACTOR_NAMES
        if missing or unknown:
            raise ValueError(
                f"weights must cover exactly the factors {sorted(FACTOR_NAMES)}; "
                f"missing {sorted(missing)}, unknown {sorted(unknown)}"
            )
        total = sum(self.weights.values())
        if not math.isclose(total, 1.0, abs_tol=1e-9):
            raise ValueError(f"weights must sum to 1.0, got {total}")
        return self


def load_tier_config(path: Path) -> TierConfig:
    return TierConfig.model_validate(yaml.safe_load(path.read_text()))


# ---------- normalizers (each returns 0..1, higher is riskier) ----------
def points_factor(points: int) -> float:
    return min(points / INELIGIBLE_AT_POINTS, 1.0)


def experience_factor(years_licensed: int) -> float:
    if years_licensed < 3:
        return 1.0
    if years_licensed <= 7:
        return 0.5
    return 0.0


def mileage_factor(annual_mileage: int) -> float:
    if annual_mileage < 7_500:
        return 0.0
    if annual_mileage <= 15_000:
        return 0.5
    return 1.0


def claims_factor(non_at_fault_claims: int) -> float:
    return min(non_at_fault_claims / 3, 1.0)


def vehicle_value_factor(value_usd: int) -> float:
    # Over $80k is the high-value band, which is also a refer trigger.
    if value_usd < 25_000:
        return 0.0
    if value_usd <= 80_000:
        return 0.5
    return 1.0


def safety_factor(safety_rating: int) -> float:
    # 5 stars = 0.0, each star lost adds 0.25, 1 star = 1.0.
    return (5 - safety_rating) / 4


def vehicle_factor(value_usd: int, safety_rating: int) -> float:
    return (vehicle_value_factor(value_usd) + safety_factor(safety_rating)) / 2


def territory_factor(garaging_zip: str, bands: TerritoryBands) -> float:
    return bands.zip_prefix_scores.get(garaging_zip[:3], bands.default)


# ---------- base score ----------
class RiskInputs(DomainModel):
    points: int = Field(ge=0)
    years_licensed: int = Field(ge=0)
    annual_mileage: int = Field(ge=0)
    vehicle_value_usd: int = Field(ge=0)
    safety_rating: int = Field(ge=1, le=5)
    non_at_fault_claims: int = Field(ge=0)
    garaging_zip: Zip


class ScoreBreakdown(DomainModel):
    total: Score
    contributions: dict[str, float]  # weight x normalized factor, per factor


def base_score(inputs: RiskInputs, config: TierConfig) -> ScoreBreakdown:
    factors = {
        "points": points_factor(inputs.points),
        "experience": experience_factor(inputs.years_licensed),
        "mileage": mileage_factor(inputs.annual_mileage),
        "vehicle": vehicle_factor(inputs.vehicle_value_usd, inputs.safety_rating),
        "claims": claims_factor(inputs.non_at_fault_claims),
        "territory": territory_factor(inputs.garaging_zip, config.territory),
    }
    contributions = {name: config.weights[name] * value for name, value in factors.items()}
    # Float addition can land a hair above 1.0 when every factor is maxed.
    return ScoreBreakdown(total=min(sum(contributions.values()), 1.0), contributions=contributions)


# ---------- LLM adjustment ----------
class AdjustmentProposal(DomainModel):
    """The risk scoring LLM's output schema; the bound is enforced at validation time."""

    adjustment: Bounded
    factor: NonBlank  # the factor the adjustment relies on
    rationale: NonBlank


class ClampedAdjustment(DomainModel):
    adjustment: Bounded
    adjustment_clamped: bool
    confidence_deduction: float = Field(ge=0.0)


def clamp_adjustment(raw: float) -> ClampedAdjustment:
    """Clamp an adjustment still out of bounds after the repair retry, and flag it."""
    clamped = max(-ADJUSTMENT_BOUND, min(ADJUSTMENT_BOUND, raw))
    was_clamped = clamped != raw
    return ClampedAdjustment(
        adjustment=clamped,
        adjustment_clamped=was_clamped,
        confidence_deduction=CLAMP_CONFIDENCE_DEDUCTION if was_clamped else 0.0,
    )


# ---------- final score and tier ----------
def final_score(base: float, adjustment: float) -> float:
    return max(0.0, min(1.0, base + adjustment))


def tier_for(score: float) -> Tier:
    if score < PREFERRED_BELOW:
        return Tier.PREFERRED
    if score < STANDARD_BELOW:
        return Tier.STANDARD
    return Tier.NONSTANDARD
