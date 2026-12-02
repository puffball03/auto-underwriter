from datetime import date
from typing import Any

import pytest

from underwriting.domain.decision_policy import PolicyInputs, confidence, decide
from underwriting.domain.models import (
    DriverEligibility,
    DrivingEvent,
    EligibilityResult,
    EventType,
    GuardOutcome,
    Outcome,
    Risk,
    Source,
    Tier,
)
from underwriting.domain.reason_codes import ReasonCode
from underwriting.domain.scoring import tier_for

SPEEDING = DrivingEvent(event_date=date(2025, 6, 14), event_type=EventType.SPEEDING_1_TO_14)
DUI = DrivingEvent(event_date=date(2025, 12, 1), event_type=EventType.DUI)


def _eligibility(
    guard: GuardOutcome = GuardOutcome.ELIGIBLE,
    points: int = 0,
    codes: tuple[ReasonCode, ...] = (),
) -> EligibilityResult:
    driver = DriverEligibility(
        license_number="P0001",
        points=points,
        disqualifiers=[],
        eligible=guard is not GuardOutcome.DENY,
    )
    return EligibilityResult(drivers=[driver], guard_outcome=guard, reason_codes=list(codes))


def _risk(score: float = 0.10, clamped: bool = False) -> Risk:
    return Risk(
        base_score=score,
        adjustment=0.0,
        adjustment_clamped=clamped,
        final_score=score,
        tier=tier_for(score),
    )


ELIGIBLE = _eligibility()
INELIGIBLE_POINTS = _eligibility(GuardOutcome.DENY, points=7, codes=(ReasonCode.INELIGIBLE_POINTS,))
DUI_DENY = _eligibility(GuardOutcome.DENY, codes=(ReasonCode.DISQUALIFIER_DUI,))
HOUSEHOLD_REFER = _eligibility(GuardOutcome.REFER, codes=(ReasonCode.HOUSEHOLD_DRIVER_INELIGIBLE,))

# APP-0001-like: eligible, clean, preferred, a $24k sedan. Every test changes only what it names.
CLEAN: dict[str, Any] = {"eligibility": ELIGIBLE, "risk": _risk(), "vehicle_value_usd": 24_000}

# Each refer trigger alone on an otherwise clean case, with the reason code it must add.
REFER_TRIGGERS: list[tuple[str, dict[str, Any], ReasonCode]] = [
    (
        "missing-required-field",
        {"missing_required_fields": ["vehicle.vin"], "eligibility": None, "risk": None},
        ReasonCode.MISSING_REQUIRED_FIELD,
    ),
    (
        "escalation",
        {"escalations": [ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT], "risk": None},
        ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT,
    ),
    ("mvr-not-found", {"not_found": {Source.MVR}}, ReasonCode.MVR_NOT_FOUND),
    ("vin-not-found", {"not_found": {Source.VIN}}, ReasonCode.VIN_NOT_FOUND),
    (
        "low-confidence",
        {"missing_optional_fields": ["phone", "email", "ownership"]},
        ReasonCode.LOW_CONFIDENCE,
    ),
    ("discrepancy", {"discrepancies": [SPEEDING]}, ReasonCode.MATERIAL_DISCREPANCY),
    ("household", {"eligibility": HOUSEHOLD_REFER}, ReasonCode.HOUSEHOLD_DRIVER_INELIGIBLE),
    ("high-vehicle-value", {"vehicle_value_usd": 80_001}, ReasonCode.HIGH_VEHICLE_VALUE),
    (
        "near-tier-cutoff",
        {"risk": _risk(0.29), "eligibility": _eligibility(points=5)},
        ReasonCode.NEAR_TIER_CUTOFF,
    ),
]
TRIGGER_IDS = [trigger_id for trigger_id, _, _ in REFER_TRIGGERS]
TRIGGER_CASES = [(overrides, code) for _, overrides, code in REFER_TRIGGERS]

# Eligible (or household-refer) cases, including one that stacks every negative signal short of
# ineligibility as an attempt to force a deny. None of them may be denied.
ELIGIBLE_CASES: list[tuple[str, dict[str, Any]]] = [
    ("clean", {}),
    ("household-refer", {"eligibility": HOUSEHOLD_REFER}),
    *[(trigger_id, overrides) for trigger_id, overrides, _ in REFER_TRIGGERS],
    (
        "forced-deny-attempt",
        {
            "risk": _risk(1.0, clamped=True),
            "discrepancies": [SPEEDING, DUI],
            "missing_optional_fields": ["phone", "email", "ownership", "anti_theft_devices"],
            "not_found": {Source.CLAIMS},
            "claims_unavailable": True,
            "vehicle_value_usd": 250_000,
        },
    ),
]


def _inputs(**overrides: Any) -> PolicyInputs:
    return PolicyInputs.model_validate({**CLEAN, **overrides})


# ---------- confidence ----------
def test_confidence_clean_case_is_one():
    assert confidence(_inputs()) == pytest.approx(1.0)


def test_confidence_missing_optional_field_deducts_fifteen_hundredths():
    assert confidence(_inputs(missing_optional_fields=["phone"])) == pytest.approx(0.85)


def test_confidence_claims_not_found_deducts_twenty_hundredths():
    assert confidence(_inputs(not_found={Source.CLAIMS})) == pytest.approx(0.80)


def test_confidence_claims_unavailable_deducts_twenty_hundredths():
    assert confidence(_inputs(claims_unavailable=True)) == pytest.approx(0.80)


def test_confidence_each_discrepancy_deducts_quarter():
    assert confidence(_inputs(discrepancies=[SPEEDING, DUI])) == pytest.approx(0.50)


def test_confidence_clamped_adjustment_deducts_tenth():
    assert confidence(_inputs(risk=_risk(clamped=True))) == pytest.approx(0.90)


def test_confidence_mvr_not_found_deducts_nothing():
    # MVR not found refers outright instead of lowering confidence.
    assert confidence(_inputs(not_found={Source.MVR})) == pytest.approx(1.0)


def test_confidence_never_drops_below_zero():
    inputs = _inputs(
        discrepancies=[SPEEDING, DUI],
        missing_optional_fields=["phone", "email", "ownership", "anti_theft_devices"],
    )

    assert confidence(inputs) == pytest.approx(0.0)


def test_decide_reports_confidence():
    assert decide(_inputs(missing_optional_fields=["phone"])).confidence == pytest.approx(0.85)


# ---------- approve ----------
def test_decide_clean_case_approves():
    assert decide(_inputs()).outcome is Outcome.APPROVE


def test_decide_approve_carries_risk_tier():
    assert decide(_inputs()).tier is Tier.PREFERRED


def test_decide_approve_carries_final_score():
    assert decide(_inputs()).risk_score == pytest.approx(0.10)


def test_decide_clean_case_has_no_reason_codes():
    assert decide(_inputs()).reason_codes == []


def test_decide_claims_unavailable_alone_still_approves():
    # Claims failing after retries lowers confidence to 0.80 but a clean applicant can be approved.
    assert decide(_inputs(claims_unavailable=True)).outcome is Outcome.APPROVE


def test_decide_claims_unavailable_code_kept_on_approve():
    assert decide(_inputs(claims_unavailable=True)).reason_codes == [ReasonCode.CLAIMS_UNAVAILABLE]


# ---------- refer triggers, each alone ----------
@pytest.mark.parametrize(("overrides", "code"), TRIGGER_CASES, ids=TRIGGER_IDS)
def test_decide_refer_trigger_alone_refers(overrides: dict[str, Any], code: ReasonCode):
    assert decide(_inputs(**overrides)).outcome is Outcome.REFER


@pytest.mark.parametrize(("overrides", "code"), TRIGGER_CASES, ids=TRIGGER_IDS)
def test_decide_refer_trigger_alone_adds_its_reason_code(
    overrides: dict[str, Any], code: ReasonCode
):
    assert code in decide(_inputs(**overrides)).reason_codes


# ---------- refer trigger boundaries ----------
def test_decide_confidence_exactly_seventy_hundredths_approves():
    # Two missing optional fields: 1.0 - 0.30 = 0.70, which is not under 0.70.
    assert decide(_inputs(missing_optional_fields=["phone", "email"])).outcome is Outcome.APPROVE


def test_decide_vehicle_exactly_eighty_thousand_approves():
    assert decide(_inputs(vehicle_value_usd=80_000)).outcome is Outcome.APPROVE


def test_decide_near_cutoff_with_four_points_approves():
    inputs = _inputs(risk=_risk(0.29), eligibility=_eligibility(points=4))

    assert decide(inputs).outcome is Outcome.APPROVE


def test_decide_five_points_away_from_cutoff_approves():
    inputs = _inputs(risk=_risk(0.25), eligibility=_eligibility(points=5))

    assert decide(inputs).outcome is Outcome.APPROVE


def test_decide_six_points_just_above_upper_cutoff_refers():
    inputs = _inputs(risk=_risk(0.62), eligibility=_eligibility(points=6))

    assert decide(inputs).outcome is Outcome.REFER


# ---------- precedence ----------
def test_decide_missing_required_field_beats_ineligible():
    inputs = _inputs(missing_required_fields=["vehicle.vin"], eligibility=INELIGIBLE_POINTS)

    assert decide(inputs).outcome is Outcome.REFER


def test_decide_escalation_beats_ineligible():
    inputs = _inputs(
        escalations=[ReasonCode.ESCALATED_RECOMMENDATION_TIMEOUT],
        eligibility=INELIGIBLE_POINTS,
        risk=None,
    )

    assert decide(inputs).outcome is Outcome.REFER


def test_decide_ineligible_denies():
    assert decide(_inputs(eligibility=INELIGIBLE_POINTS, risk=None)).outcome is Outcome.DENY


def test_decide_ineligible_beats_discrepancy():
    inputs = _inputs(eligibility=INELIGIBLE_POINTS, risk=None, discrepancies=[SPEEDING])

    assert decide(inputs).outcome is Outcome.DENY


def test_decide_ineligible_beats_high_vehicle_value():
    inputs = _inputs(eligibility=INELIGIBLE_POINTS, risk=None, vehicle_value_usd=95_000)

    assert decide(inputs).outcome is Outcome.DENY


def test_decide_undisclosed_dui_on_mvr_denies():
    inputs = _inputs(eligibility=DUI_DENY, risk=None, discrepancies=[DUI])

    assert decide(inputs).outcome is Outcome.DENY


def test_decide_undisclosed_dui_on_mvr_keeps_both_codes():
    inputs = _inputs(eligibility=DUI_DENY, risk=None, discrepancies=[DUI])

    reason_codes = decide(inputs).reason_codes

    assert {ReasonCode.DISQUALIFIER_DUI, ReasonCode.MATERIAL_DISCREPANCY} <= set(reason_codes)


# ---------- every applicable reason code kept ----------
def test_decide_refer_keeps_every_trigger_code():
    inputs = _inputs(discrepancies=[SPEEDING], vehicle_value_usd=95_000)

    reason_codes = decide(inputs).reason_codes

    assert {ReasonCode.MATERIAL_DISCREPANCY, ReasonCode.HIGH_VEHICLE_VALUE} <= set(reason_codes)


def test_decide_data_refer_keeps_later_trigger_codes():
    inputs = _inputs(not_found={Source.VIN}, vehicle_value_usd=95_000)

    reason_codes = decide(inputs).reason_codes

    assert {ReasonCode.VIN_NOT_FOUND, ReasonCode.HIGH_VEHICLE_VALUE} <= set(reason_codes)


def test_decide_missing_required_refer_keeps_ineligibility_code():
    inputs = _inputs(missing_required_fields=["vehicle.vin"], eligibility=INELIGIBLE_POINTS)

    assert ReasonCode.INELIGIBLE_POINTS in decide(inputs).reason_codes


def test_decide_escalation_keeps_budget_exceeded_code():
    inputs = _inputs(
        escalations=[ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT, ReasonCode.BUDGET_EXCEEDED],
        risk=None,
    )

    assert ReasonCode.BUDGET_EXCEEDED in decide(inputs).reason_codes


def test_decide_reason_codes_have_no_duplicates():
    inputs = _inputs(discrepancies=[SPEEDING, DUI])

    reason_codes = decide(inputs).reason_codes

    assert len(reason_codes) == len(set(reason_codes))


# ---------- deny leaves tier and risk score None ----------
def test_decide_deny_has_no_tier():
    assert decide(_inputs(eligibility=INELIGIBLE_POINTS, risk=None)).tier is None


def test_decide_deny_has_no_risk_score():
    assert decide(_inputs(eligibility=INELIGIBLE_POINTS, risk=None)).risk_score is None


def test_decide_deny_drops_risk_even_if_one_was_supplied():
    # Risk scoring never runs on a deny; a stray risk result must not leak a tier onto it.
    assert decide(_inputs(eligibility=INELIGIBLE_POINTS)).tier is None


# ---------- refer carries what is known ----------
def test_decide_refer_after_risk_scoring_keeps_tier():
    assert decide(_inputs(discrepancies=[SPEEDING])).tier is Tier.PREFERRED


def test_decide_refer_before_risk_scoring_has_no_tier():
    inputs = _inputs(escalations=[ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT], risk=None)

    assert decide(inputs).tier is None


# ---------- inconsistent inputs ----------
def test_decide_eligible_without_risk_or_refer_reason_raises():
    # An eligible case reaches the policy either scored or escalated; anything else is a wiring bug.
    with pytest.raises(ValueError, match="risk"):
        decide(_inputs(risk=None))


def test_decide_without_eligibility_or_refer_reason_raises():
    with pytest.raises(ValueError, match="eligibility"):
        decide(_inputs(eligibility=None))


# ---------- invariant: no eligible person is ever denied ----------
@pytest.mark.parametrize(
    "overrides",
    [overrides for _, overrides in ELIGIBLE_CASES],
    ids=[case_id for case_id, _ in ELIGIBLE_CASES],
)
def test_decide_never_denies_an_eligible_person(overrides: dict[str, Any]):
    assert decide(_inputs(**overrides)).outcome is not Outcome.DENY
