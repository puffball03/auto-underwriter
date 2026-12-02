from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from underwriting.domain.models import Tier
from underwriting.domain.scoring import (
    AdjustmentProposal,
    RiskInputs,
    TerritoryBands,
    base_score,
    claims_factor,
    clamp_adjustment,
    experience_factor,
    final_score,
    load_tier_config,
    mileage_factor,
    points_factor,
    safety_factor,
    territory_factor,
    tier_for,
    vehicle_factor,
    vehicle_value_factor,
)

CONFIG_FILE = Path(__file__).parents[3] / "config" / "tier_weights.yaml"
CONFIG = load_tier_config(CONFIG_FILE)

FACTOR_NAMES = {"points", "experience", "mileage", "vehicle", "claims", "territory"}

# Lowest band of every factor; garaging ZIP 08540 is in a 0.0 territory band in the config.
ZERO_RISK: dict[str, Any] = {
    "points": 0,
    "years_licensed": 10,
    "annual_mileage": 5_000,
    "vehicle_value_usd": 10_000,
    "safety_rating": 5,
    "non_at_fault_claims": 0,
    "garaging_zip": "08540",
}

# Highest band of every factor; ZIP 07102 (Newark) is in a 1.0 territory band in the config.
MAX_RISK: dict[str, Any] = {
    "points": 7,
    "years_licensed": 1,
    "annual_mileage": 20_000,
    "vehicle_value_usd": 95_000,
    "safety_rating": 1,
    "non_at_fault_claims": 3,
    "garaging_zip": "07102",
}

# APP-0001: 10 yrs licensed, clean, sedan ($24k, 5 stars), 9k mi -> only mileage scores (0.5).
APP_0001 = {**ZERO_RISK, "annual_mileage": 9_000, "vehicle_value_usd": 24_000}
APP_0001_BASE = 0.15 * 0.5

# APP-0006: 2 yrs licensed, 18k mi, sports car under $80k (3 stars), 4 points.
APP_0006 = {
    **ZERO_RISK,
    "points": 4,
    "years_licensed": 2,
    "annual_mileage": 18_000,
    "vehicle_value_usd": 60_000,
    "safety_rating": 3,
}
APP_0006_BASE = 0.40 * 4 / 7 + 0.20 * 1.0 + 0.15 * 1.0 + 0.15 * 0.5

VALID_CONFIG_YAML = """\
weights:
  points: 0.40
  experience: 0.20
  mileage: 0.15
  vehicle: 0.15
  claims: 0.05
  territory: 0.05
territory:
  default: 0.5
  zip_prefix_scores:
    "085": 0.0
"""

TERRITORY = TerritoryBands(default=0.5, zip_prefix_scores={"085": 0.0, "071": 1.0})


def _inputs(**fields: Any) -> RiskInputs:
    return RiskInputs.model_validate(fields)


def _write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "tier_weights.yaml"
    path.write_text(text)
    return path


def _band_cases(cases: list[tuple[int, float]]) -> dict[str, Any]:
    return {"argvalues": cases, "ids": [str(value) for value, _ in cases]}


# ---------- config ----------
def test_tier_config_weights_sum_to_one():
    assert sum(CONFIG.weights.values()) == pytest.approx(1.0)


def test_tier_config_covers_every_factor():
    assert set(CONFIG.weights) == FACTOR_NAMES


def test_tier_config_record_outweighs_experience_outweighs_mileage():
    # Driving record matters most; the ticket's "mileage > experience" contradicts its own weights
    # (experience 0.20, mileage 0.15), so this asserts the order the weights actually give.
    weights = CONFIG.weights

    order = [weights["points"], weights["experience"], weights["mileage"]]

    assert order == sorted(order, reverse=True)


def test_load_tier_config_valid_file_loads(tmp_path: Path):
    # Sanity check for the invalid-file tests below: they each change one line of this text.
    path = _write_config(tmp_path, VALID_CONFIG_YAML)

    config = load_tier_config(path)

    assert config.weights["points"] == pytest.approx(0.40)


def test_load_tier_config_weights_not_summing_to_one_raises(tmp_path: Path):
    path = _write_config(tmp_path, VALID_CONFIG_YAML.replace("points: 0.40", "points: 0.30"))

    with pytest.raises(ValueError, match=r"sum to 1\.0"):
        load_tier_config(path)


def test_load_tier_config_missing_factor_raises(tmp_path: Path):
    path = _write_config(
        tmp_path,
        VALID_CONFIG_YAML.replace("  claims: 0.05\n", "").replace(
            "territory: 0.05", "territory: 0.10"
        ),
    )

    with pytest.raises(ValueError, match="claims"):
        load_tier_config(path)


# ---------- normalizers at band edges ----------
@pytest.mark.parametrize(
    ("points", "expected"),
    **_band_cases([(0, 0.0), (1, 1 / 7), (6, 6 / 7), (7, 1.0), (10, 1.0)]),
)
def test_points_factor_is_points_over_seven_capped_at_one(points: int, expected: float):
    assert points_factor(points) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("years", "expected"),
    **_band_cases([(0, 1.0), (2, 1.0), (3, 0.5), (7, 0.5), (8, 0.0)]),
)
def test_experience_factor_band_edges(years: int, expected: float):
    assert experience_factor(years) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("miles", "expected"),
    **_band_cases([(0, 0.0), (7_499, 0.0), (7_500, 0.5), (15_000, 0.5), (15_001, 1.0)]),
)
def test_mileage_factor_band_edges(miles: int, expected: float):
    assert mileage_factor(miles) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("claims", "expected"),
    **_band_cases([(0, 0.0), (1, 1 / 3), (3, 1.0), (5, 1.0)]),
)
def test_claims_factor_is_count_over_three_capped_at_one(claims: int, expected: float):
    assert claims_factor(claims) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("value_usd", "expected"),
    # Over $80k is the "high value" band that is also a refer trigger.
    **_band_cases([(24_999, 0.0), (25_000, 0.5), (80_000, 0.5), (80_001, 1.0)]),
)
def test_vehicle_value_factor_band_edges(value_usd: int, expected: float):
    assert vehicle_value_factor(value_usd) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("rating", "expected"),
    **_band_cases([(5, 0.0), (4, 0.25), (3, 0.5), (2, 0.75), (1, 1.0)]),
)
def test_safety_factor_falls_as_rating_rises(rating: int, expected: float):
    assert safety_factor(rating) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("value_usd", "rating", "expected"),
    [(10_000, 5, 0.0), (50_000, 3, 0.5), (95_000, 1, 1.0), (95_000, 5, 0.5)],
    ids=["cheap-safe", "mid-mid", "costly-unsafe", "costly-safe"],
)
def test_vehicle_factor_averages_value_and_safety(value_usd: int, rating: int, expected: float):
    assert vehicle_factor(value_usd, rating) == pytest.approx(expected)


def test_territory_factor_known_prefix_uses_its_band():
    assert territory_factor("07102", TERRITORY) == pytest.approx(1.0)


def test_territory_factor_unknown_prefix_uses_default():
    assert territory_factor("08901", TERRITORY) == pytest.approx(0.5)


# ---------- base score ----------
def test_base_score_zero_risk_applicant_is_zero():
    assert base_score(_inputs(**ZERO_RISK), CONFIG).total == pytest.approx(0.0)


def test_base_score_max_risk_applicant_is_one():
    assert base_score(_inputs(**MAX_RISK), CONFIG).total == pytest.approx(1.0)


def test_base_score_single_maxed_factor_scores_its_weight():
    inputs = _inputs(**{**ZERO_RISK, "points": 7})

    score = base_score(inputs, CONFIG)

    assert score.total == pytest.approx(0.40)


def test_base_score_app_0001_matches_hand_calculation():
    assert base_score(_inputs(**APP_0001), CONFIG).total == pytest.approx(APP_0001_BASE)


def test_base_score_app_0006_matches_hand_calculation():
    assert base_score(_inputs(**APP_0006), CONFIG).total == pytest.approx(APP_0006_BASE)


def test_base_score_reports_a_contribution_per_factor():
    assert set(base_score(_inputs(**APP_0001), CONFIG).contributions) == FACTOR_NAMES


def test_base_score_contribution_is_weight_times_factor():
    contributions = base_score(_inputs(**APP_0001), CONFIG).contributions

    assert contributions["mileage"] == pytest.approx(0.15 * 0.5)


# ---------- adjustment schema (LLM output) ----------
@pytest.mark.parametrize("adjustment", [-0.051, 0.051], ids=["below", "above"])
def test_adjustment_proposal_beyond_bound_is_rejected(adjustment: float):
    with pytest.raises(ValidationError):
        AdjustmentProposal(adjustment=adjustment, factor="mileage", rationale="Long commute.")


@pytest.mark.parametrize("adjustment", [-0.05, 0.05], ids=["lower-edge", "upper-edge"])
def test_adjustment_proposal_at_bound_is_accepted(adjustment: float):
    proposal = AdjustmentProposal(adjustment=adjustment, factor="mileage", rationale="Commute.")

    assert proposal.adjustment == pytest.approx(adjustment)


def test_adjustment_proposal_blank_factor_is_rejected():
    # Sonnet must name the factor it relies on.
    with pytest.raises(ValidationError):
        AdjustmentProposal(adjustment=0.02, factor="", rationale="Long commute.")


# ---------- clamp and flag ----------
@pytest.mark.parametrize(
    ("raw", "expected"), [(0.08, 0.05), (-0.08, -0.05)], ids=["above", "below"]
)
def test_clamp_adjustment_out_of_bounds_clamps_to_bound(raw: float, expected: float):
    assert clamp_adjustment(raw).adjustment == pytest.approx(expected)


def test_clamp_adjustment_out_of_bounds_sets_clamped_flag():
    assert clamp_adjustment(0.08).adjustment_clamped is True


def test_clamp_adjustment_out_of_bounds_deducts_confidence():
    assert clamp_adjustment(0.08).confidence_deduction == pytest.approx(0.10)


def test_clamp_adjustment_in_bounds_keeps_value():
    assert clamp_adjustment(0.03).adjustment == pytest.approx(0.03)


def test_clamp_adjustment_in_bounds_does_not_flag():
    assert clamp_adjustment(0.03).adjustment_clamped is False


def test_clamp_adjustment_in_bounds_deducts_nothing():
    assert clamp_adjustment(0.03).confidence_deduction == pytest.approx(0.0)


def test_clamp_adjustment_exactly_at_bound_does_not_flag():
    assert clamp_adjustment(-0.05).adjustment_clamped is False


# ---------- final score ----------
def test_final_score_adds_adjustment_to_base():
    assert final_score(0.50, 0.03) == pytest.approx(0.53)


def test_final_score_above_one_clamps_to_one():
    assert final_score(0.98, 0.05) == pytest.approx(1.0)


def test_final_score_below_zero_clamps_to_zero():
    assert final_score(0.02, -0.05) == pytest.approx(0.0)


# ---------- tier cutoffs ----------
@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, Tier.PREFERRED),
        (0.2999, Tier.PREFERRED),
        (0.30, Tier.STANDARD),
        (0.5999, Tier.STANDARD),
        (0.60, Tier.NONSTANDARD),
        (1.0, Tier.NONSTANDARD),
    ],
    ids=["0.0", "0.2999", "0.30", "0.5999", "0.60", "1.0"],
)
def test_tier_for_cutoffs(score: float, expected: Tier):
    assert tier_for(score) is expected


def test_tier_for_app_0001_is_preferred():
    assert tier_for(APP_0001_BASE) is Tier.PREFERRED


def test_tier_for_app_0006_is_nonstandard():
    assert tier_for(APP_0006_BASE) is Tier.NONSTANDARD
