"""Risk scoring agent: code computes the base score; Sonnet may nudge it by at most +/-0.05.

An out-of-bounds adjustment gets one schema repair, then is clamped and flagged. It never
escalates: a bad nudge costs confidence, not the case.
"""

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tests.fakes.clock import FakeClock, FakeSleeper
from tests.fakes.llm import SpyLLMClient, StubLLMClient
from underwriting.adapters.fault_injection import FaultInjectingLLMClient, FaultPlan, parse_faults
from underwriting.agents.risk_scoring import (
    PROMPT_FILE,
    RISK_TIMEOUT_S,
    AdjustmentDraft,
    RiskScoringResult,
    risk_scoring_agent,
)
from underwriting.domain.models import (
    Address,
    Applicant,
    ClaimRecord,
    Driver,
    DriverEligibility,
    EligibilityResult,
    EnrichmentResult,
    GuardOutcome,
    PrimaryUse,
    Tier,
    Vehicle,
    VehicleRecord,
)
from underwriting.domain.reason_codes import Agent
from underwriting.domain.scoring import (
    CLAMP_CONFIDENCE_DEDUCTION,
    FACTOR_NAMES,
    RiskInputs,
    base_score,
    load_tier_config,
)
from underwriting.ports.llm import LLMClient
from underwriting.reliability.retry import Attempt, CaseBudget, with_retry

ROOT = Path(__file__).parents[3]
CONFIG = load_tier_config(ROOT / "config" / "tier_weights.yaml")
START = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
APPLICATION_DATE = date(2026, 11, 15)
LICENSE = "W3157 42086 19734"

# APP-0001: 10 years licensed, 9,000 miles, $24.5k 5-star sedan, Princeton (085 = 0.0 territory).
APPLICANT = Applicant(
    drivers=[
        Driver(
            full_name="Dana Whitfield",
            date_of_birth=date(1984, 3, 14),
            license_number=LICENSE,
            year_first_licensed=2016,
            disclosures=[],
        )
    ],
    address=Address(street="14 Alexander St", city="Princeton", state="NJ", garaging_zip="08540"),
    vehicle=Vehicle(vin="1HGCV1F34MA012345", annual_mileage=9000, primary_use=PrimaryUse.COMMUTE),
)
VEHICLE = VehicleRecord(
    vin="1HGCV1F34MA012345",
    make="Honda",
    model="Accord",
    year=2021,
    value_usd=24500,
    safety_rating=5,
)
ENRICHMENT = EnrichmentResult(vehicle=VEHICLE)
ELIGIBLE = EligibilityResult(
    drivers=[DriverEligibility(license_number=LICENSE, points=0, eligible=True)],
    guard_outcome=GuardOutcome.ELIGIBLE,
)
APP_0001_INPUTS = RiskInputs(
    points=0,
    years_licensed=10,
    annual_mileage=9000,
    vehicle_value_usd=24500,
    safety_rating=5,
    non_at_fault_claims=0,
    garaging_zip="08540",
)

DRAFT = AdjustmentDraft(
    adjustment=0.02, factor="mileage", rationale="A daily commute adds exposure."
)


def _draft(adjustment: float, factor: str = "mileage") -> AdjustmentDraft:
    return AdjustmentDraft(adjustment=adjustment, factor=factor, rationale="Reasoned nudge.")


def _run(
    draft: AdjustmentDraft = DRAFT,
    *,
    applicant: Applicant = APPLICANT,
    enrichment: EnrichmentResult = ENRICHMENT,
    eligibility: EligibilityResult = ELIGIBLE,
    attempt: Attempt | None = None,
    llm: LLMClient | None = None,
) -> RiskScoringResult:
    return risk_scoring_agent(
        applicant,
        enrichment=enrichment,
        eligibility=eligibility,
        application_date=APPLICATION_DATE,
        config=CONFIG,
        llm=llm or StubLLMClient({"reasoning": draft}),
        attempt=attempt,
    )


def _repair() -> Attempt:
    try:
        _run(_draft(0.08))
    except ValidationError as error:
        return Attempt(number=2, repair_of=error)
    raise AssertionError("an out-of-bounds first answer should fail validation")


def _with_retry(llm: LLMClient) -> RiskScoringResult:
    clock = FakeClock(START)
    return with_retry(
        lambda attempt: _run(llm=llm, attempt=attempt),
        agent=Agent.RISK_SCORING,
        budget=CaseBudget(clock, started_at=clock.monotonic()),
        sleeper=FakeSleeper(clock),
    )


def _spy(draft: AdjustmentDraft = DRAFT, attempt: Attempt | None = None) -> SpyLLMClient:
    spy = SpyLLMClient({"reasoning": draft})
    _run(llm=spy, attempt=attempt)
    return spy


def _with(**changes: Any) -> Applicant:
    return APPLICANT.model_copy(update=changes)


# ---------- the LLM call ----------
def test_risk_scoring_asks_the_reasoning_role():
    assert _spy().calls[0].role == "reasoning"


def test_risk_scoring_asks_for_the_draft_schema():
    assert _spy().calls[0].schema is AdjustmentDraft


def test_risk_scoring_uses_the_eight_second_timeout():
    assert _spy().calls[0].timeout_s == pytest.approx(RISK_TIMEOUT_S)


def test_risk_scoring_timeout_is_eight_seconds():
    assert pytest.approx(8.0) == RISK_TIMEOUT_S


def test_risk_scoring_labels_its_prompt_version():
    assert _spy().calls[0].prompt_version == "risk_v1"


def test_risk_scoring_system_message_is_the_prompt_file():
    assert _spy().calls[0].messages[0].content == PROMPT_FILE.read_text().strip()


def test_risk_scoring_sends_the_base_score():
    assert "0.075" in _spy().calls[0].prompt_text


def test_risk_scoring_sends_every_factor_contribution():
    prompt = _spy().calls[0].prompt_text

    assert sorted(name for name in FACTOR_NAMES if f'"{name}"' in prompt) == sorted(FACTOR_NAMES)


def test_risk_scoring_prompt_states_the_bound():
    assert "0.05" in PROMPT_FILE.read_text()


def test_risk_scoring_prompt_names_every_factor():
    prompt = PROMPT_FILE.read_text()

    assert sorted(name for name in FACTOR_NAMES if name in prompt) == sorted(FACTOR_NAMES)


def test_risk_scoring_schema_advertises_the_bound_to_the_model():
    properties = AdjustmentDraft.model_json_schema()["properties"]["adjustment"]

    assert (properties["minimum"], properties["maximum"]) == (-0.05, 0.05)


def test_risk_scoring_llm_failure_propagates_for_the_retry_layer():
    llm = FaultInjectingLLMClient(
        StubLLMClient({"reasoning": DRAFT}),
        FaultPlan(parse_faults("risk_scoring:timeout:APP-0001:always")),
        agent=Agent.RISK_SCORING,
        case_id="APP-0001",
    )

    with pytest.raises(TimeoutError):
        _run(llm=llm)


# ---------- base score: code's, unchanged ----------
def test_risk_scoring_base_score_is_the_deterministic_score():
    assert _run().risk.base_score == pytest.approx(base_score(APP_0001_INPUTS, CONFIG).total)


def test_risk_scoring_base_score_ignores_the_models_adjustment():
    assert _run(_draft(0.04)).risk.base_score == pytest.approx(_run(_draft(-0.04)).risk.base_score)


def test_risk_scoring_records_every_factor_contribution():
    assert set(_run().risk.factors) == FACTOR_NAMES


def test_risk_scoring_counts_years_licensed_from_the_application_date():
    # 2026 - 2016 = 10 years: the experience factor is 0.
    assert _run().risk.factors["experience"] == pytest.approx(0.0)


def test_risk_scoring_counts_non_at_fault_claims():
    claims = [
        ClaimRecord(claim_date=date(2025, 1, 5), description="Struck while parked", at_fault=False)
    ]

    result = _run(enrichment=ENRICHMENT.model_copy(update={"claims": claims}))

    assert result.risk.factors["claims"] == pytest.approx(0.05 / 3)


def test_risk_scoring_ignores_at_fault_claims_in_the_claims_factor():
    claims = [ClaimRecord(claim_date=date(2025, 3, 2), description="Rear-ended", at_fault=True)]

    result = _run(enrichment=ENRICHMENT.model_copy(update={"claims": claims}))

    assert result.risk.factors["claims"] == pytest.approx(0.0)


# ---------- adjustment within bounds ----------
def test_risk_scoring_applies_the_adjustment_to_the_final_score():
    assert _run(_draft(0.02)).risk.final_score == pytest.approx(0.075 + 0.02)


def test_risk_scoring_records_the_adjustment():
    assert _run(_draft(-0.03)).risk.adjustment == pytest.approx(-0.03)


def test_risk_scoring_records_the_cited_factor():
    assert _run(_draft(0.01, factor="vehicle")).factor == "vehicle"


def test_risk_scoring_keeps_the_rationale():
    assert _run().rationale == "A daily commute adds exposure."


def test_risk_scoring_in_bounds_adjustment_is_not_clamped():
    assert _run().risk.adjustment_clamped is False


def test_risk_scoring_in_bounds_adjustment_costs_no_confidence():
    assert _run().confidence_deduction == pytest.approx(0.0)


def test_risk_scoring_tier_follows_the_final_score():
    assert _run().risk.tier is Tier.PREFERRED


def test_risk_scoring_final_score_never_drops_below_zero():
    # Under 7,500 miles every factor is 0, so the base is 0 and a negative nudge floors at 0.
    applicant = _with(vehicle=APPLICANT.vehicle.model_copy(update={"annual_mileage": 5000}))

    assert _run(_draft(-0.03), applicant=applicant).risk.final_score == pytest.approx(0.0)


def test_risk_scoring_unknown_factor_fails_validation():
    with pytest.raises(ValidationError):
        _run(_draft(0.02, factor="horoscope"))


# ---------- out of bounds: one repair, then clamp ----------
def test_risk_scoring_out_of_bounds_first_answer_fails_validation():
    with pytest.raises(ValidationError):
        _run(_draft(0.08))


def test_risk_scoring_repair_attempt_tells_the_model_what_failed():
    assert "failed validation" in _spy(attempt=_repair()).calls[0].prompt_text


def test_risk_scoring_first_attempt_sends_no_repair_note():
    assert "failed validation" not in _spy().calls[0].prompt_text


def test_risk_scoring_out_of_bounds_after_repair_clamps_to_the_bound():
    assert _run(_draft(0.08), attempt=_repair()).risk.adjustment == pytest.approx(0.05)


def test_risk_scoring_negative_out_of_bounds_after_repair_clamps_to_the_negative_bound():
    assert _run(_draft(-0.2), attempt=_repair()).risk.adjustment == pytest.approx(-0.05)


def test_risk_scoring_out_of_bounds_after_repair_sets_clamped_flag():
    assert _run(_draft(0.08), attempt=_repair()).risk.adjustment_clamped is True


def test_risk_scoring_clamp_costs_the_confidence_deduction():
    assert _run(_draft(0.08), attempt=_repair()).confidence_deduction == pytest.approx(
        CLAMP_CONFIDENCE_DEDUCTION
    )


def test_risk_scoring_in_bounds_repair_answer_is_used_as_is():
    assert _run(_draft(0.01), attempt=_repair()).risk.adjustment_clamped is False


def test_risk_scoring_out_of_bounds_twice_never_escalates():
    result = _with_retry(StubLLMClient({"reasoning": _draft(0.08)}))

    assert result.risk.adjustment_clamped is True


def test_risk_scoring_out_of_bounds_twice_calls_the_model_twice():
    spy = SpyLLMClient({"reasoning": _draft(0.08)})

    _with_retry(spy)

    assert len(spy.calls) == 2


# ---------- preconditions ----------
def test_risk_scoring_refuses_a_denied_applicant():
    denied = ELIGIBLE.model_copy(update={"guard_outcome": GuardOutcome.DENY})

    with pytest.raises(ValueError, match="deny"):
        _run(eligibility=denied)


def test_risk_scoring_needs_the_vehicle_record():
    with pytest.raises(ValueError, match="vehicle"):
        _run(enrichment=EnrichmentResult())


# ---------- real model (slow, paid) ----------
@pytest.mark.slow
@pytest.mark.eval
def test_real_risk_scoring_keeps_its_adjustment_within_the_bound(real_llm: LLMClient):
    # Not clamped means Sonnet itself stayed within +/-0.05 for APP-0001.
    assert _run(llm=real_llm).risk.adjustment_clamped is False
