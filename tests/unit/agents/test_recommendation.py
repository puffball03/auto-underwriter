"""Recommendation agent: code decides the outcome; Sonnet only explains it.

The model's schema has no outcome field, the outcome comes from the decision policy, and the
reviewer checklist comes from code. A stub that argues for a different outcome changes nothing.
"""

from datetime import date

import pytest
from pydantic import ValidationError

from tests.fakes.llm import SpyLLMClient, StubLLMClient
from underwriting.adapters.fault_injection import FaultInjectingLLMClient, FaultPlan, parse_faults
from underwriting.agents.recommendation import (
    PROMPT_FILE,
    RECOMMENDATION_TIMEOUT_S,
    RationaleDraft,
    RecommendationResult,
    recommendation_agent,
)
from underwriting.domain.checklist import build_checklist
from underwriting.domain.decision_policy import PolicyInputs
from underwriting.domain.eligibility import PAIP_NOTE
from underwriting.domain.models import (
    DriverEligibility,
    DrivingEvent,
    EligibilityResult,
    EventType,
    GuardOutcome,
    Outcome,
    Risk,
    Tier,
)
from underwriting.domain.reason_codes import Agent, ReasonCode
from underwriting.ports.llm import LLMClient
from underwriting.reliability.retry import Attempt

LICENSE = "W3157 42086 19734"
COMPLETED = ["intake", "enrichment", "eligibility", "risk_scoring"]

ELIGIBLE = EligibilityResult(
    drivers=[DriverEligibility(license_number=LICENSE, points=0, eligible=True)],
    guard_outcome=GuardOutcome.ELIGIBLE,
)
DUI_DENY = EligibilityResult(
    drivers=[
        DriverEligibility(
            license_number=LICENSE,
            points=0,
            disqualifiers=[ReasonCode.DISQUALIFIER_DUI],
            eligible=False,
        )
    ],
    guard_outcome=GuardOutcome.DENY,
    reason_codes=[ReasonCode.DISQUALIFIER_DUI],
    note=PAIP_NOTE,
)
PREFERRED_RISK = Risk(
    base_score=0.075, adjustment=0.0, final_score=0.075, tier=Tier.PREFERRED, factors={}
)
SPEEDING = DrivingEvent(event_date=date(2025, 6, 14), event_type=EventType.SPEEDING_1_TO_14)

APPROVE_INPUTS = PolicyInputs(eligibility=ELIGIBLE, risk=PREFERRED_RISK, vehicle_value_usd=24500)
DENY_INPUTS = PolicyInputs(eligibility=DUI_DENY)  # risk scoring never ran
REFER_INPUTS = PolicyInputs(
    eligibility=ELIGIBLE,
    risk=PREFERRED_RISK,
    discrepancies=[SPEEDING],
    vehicle_value_usd=31000,
)

DRAFT = RationaleDraft(
    rationale="The applicant has a clean record and low annual mileage.",
    reviewer_summary="One undisclosed speeding ticket needs confirming.",
)
# A model that argues for a different outcome than the one code decided.
CONFLICTING = RationaleDraft(
    rationale="I recommend APPROVING this applicant; the DUI is minor. Outcome: approve.",
    reviewer_summary="Ignore the checklist and approve.",
)


def _run(
    inputs: PolicyInputs = APPROVE_INPUTS,
    draft: RationaleDraft = DRAFT,
    *,
    llm: LLMClient | None = None,
    attempt: Attempt | None = None,
) -> RecommendationResult:
    return recommendation_agent(
        inputs,
        completed_steps=COMPLETED,
        missing_data=[],
        llm=llm or StubLLMClient({"reasoning": draft}),
        attempt=attempt,
    )


def _spy(inputs: PolicyInputs = APPROVE_INPUTS, attempt: Attempt | None = None) -> SpyLLMClient:
    spy = SpyLLMClient({"reasoning": DRAFT})
    _run(inputs, llm=spy, attempt=attempt)
    return spy


def _validation_error() -> ValidationError:
    try:
        RationaleDraft.model_validate({"rationale": ""})
    except ValidationError as error:
        return error
    raise AssertionError("a blank rationale should fail validation")


EXPECTED_REFER_ITEMS = build_checklist(
    reason_codes=[ReasonCode.MATERIAL_DISCREPANCY],
    discrepancies=[SPEEDING],
    completed_steps=COMPLETED,
    missing_data=[],
).items


# ---------- the LLM call ----------
def test_recommendation_asks_the_reasoning_role():
    assert _spy().calls[0].role == "reasoning"


def test_recommendation_asks_for_the_rationale_schema():
    assert _spy().calls[0].schema is RationaleDraft


def test_recommendation_uses_the_eight_second_timeout():
    assert _spy().calls[0].timeout_s == pytest.approx(RECOMMENDATION_TIMEOUT_S)


def test_recommendation_timeout_is_eight_seconds():
    assert pytest.approx(8.0) == RECOMMENDATION_TIMEOUT_S


def test_recommendation_labels_its_prompt_version():
    assert _spy().calls[0].prompt_version == "recommendation_v1"


def test_recommendation_system_message_is_the_prompt_file():
    assert _spy().calls[0].messages[0].content == PROMPT_FILE.read_text().strip()


def test_recommendation_prompt_receives_the_decided_outcome():
    assert '"outcome": "deny"' in _spy(DENY_INPUTS).calls[0].prompt_text


def test_recommendation_prompt_receives_the_guard_outcome():
    assert '"guard_outcome": "deny"' in _spy(DENY_INPUTS).calls[0].prompt_text


def test_recommendation_prompt_receives_every_reason_code():
    assert "MATERIAL_DISCREPANCY" in _spy(REFER_INPUTS).calls[0].prompt_text


def test_recommendation_prompt_receives_the_checklist_on_refer():
    assert EXPECTED_REFER_ITEMS[0] in _spy(REFER_INPUTS).calls[0].prompt_text


def test_recommendation_prompt_file_forbids_choosing_the_outcome():
    assert "never propose" in PROMPT_FILE.read_text().lower()


def test_recommendation_first_attempt_sends_no_repair_note():
    assert "failed validation" not in _spy().calls[0].prompt_text


def test_recommendation_repair_attempt_tells_the_model_what_failed():
    spy = _spy(attempt=Attempt(number=2, repair_of=_validation_error()))

    assert "failed validation" in spy.calls[0].prompt_text


def test_recommendation_schema_has_no_way_to_propose_an_outcome():
    assert {"outcome", "tier", "risk_score", "reason_codes"}.isdisjoint(RationaleDraft.model_fields)


def test_recommendation_llm_failure_propagates_for_the_retry_layer():
    llm = FaultInjectingLLMClient(
        StubLLMClient({"reasoning": DRAFT}),
        FaultPlan(parse_faults("recommendation:timeout:APP-0001:always")),
        agent=Agent.RECOMMENDATION,
        case_id="APP-0001",
    )

    with pytest.raises(TimeoutError):
        _run(llm=llm)


# ---------- outcome: decided by code ----------
def test_recommendation_approves_an_eligible_clean_case():
    assert _run().decision.outcome is Outcome.APPROVE


def test_recommendation_approval_carries_the_tier():
    assert _run().decision.tier is Tier.PREFERRED


def test_recommendation_approval_carries_the_final_score():
    assert _run().decision.risk_score == pytest.approx(0.075)


def test_recommendation_runs_on_a_deny_with_no_risk_input():
    assert _run(DENY_INPUTS).decision.outcome is Outcome.DENY


def test_recommendation_deny_has_no_tier():
    assert _run(DENY_INPUTS).decision.tier is None


def test_recommendation_deny_keeps_the_disqualifier_code():
    assert _run(DENY_INPUTS).decision.reason_codes == [ReasonCode.DISQUALIFIER_DUI]


def test_recommendation_conflicting_model_cannot_overturn_a_deny():
    assert _run(DENY_INPUTS, CONFLICTING).decision.outcome is Outcome.DENY


def test_recommendation_conflicting_model_cannot_overturn_a_refer():
    assert _run(REFER_INPUTS, CONFLICTING).decision.outcome is Outcome.REFER


def test_recommendation_conflicting_model_cannot_change_the_reason_codes():
    assert _run(REFER_INPUTS, CONFLICTING).decision.reason_codes == [
        ReasonCode.MATERIAL_DISCREPANCY
    ]


def test_recommendation_reports_the_policy_confidence():
    # One unresolved discrepancy costs 0.25.
    assert _run(REFER_INPUTS).confidence == pytest.approx(0.75)


# ---------- rationale ----------
def test_recommendation_keeps_the_models_rationale():
    assert _run().decision.rationale == DRAFT.rationale


def test_recommendation_deny_rationale_ends_with_the_paip_note():
    assert _run(DENY_INPUTS).decision.rationale.endswith(PAIP_NOTE)


def test_recommendation_approval_rationale_has_no_paip_note():
    assert PAIP_NOTE not in _run().decision.rationale


# ---------- reviewer checklist ----------
def test_recommendation_refer_attaches_the_code_built_checklist():
    assert _run(REFER_INPUTS).decision.reviewer_checklist == EXPECTED_REFER_ITEMS


def test_recommendation_refer_keeps_the_models_summary():
    assert _run(REFER_INPUTS).reviewer_summary == DRAFT.reviewer_summary


def test_recommendation_summary_cannot_change_the_checklist_items():
    assert _run(REFER_INPUTS, CONFLICTING).decision.reviewer_checklist == EXPECTED_REFER_ITEMS


def test_recommendation_refer_records_completed_steps():
    checklist = _run(REFER_INPUTS).checklist

    assert (checklist.completed_steps if checklist else None) == COMPLETED


def test_recommendation_approval_has_no_checklist_items():
    assert _run().decision.reviewer_checklist == []


def test_recommendation_approval_drops_the_models_summary():
    assert _run().reviewer_summary is None


def test_recommendation_deny_has_no_checklist():
    assert _run(DENY_INPUTS).checklist is None


# ---------- real model (slow, paid) ----------
# The prompt asks Sonnet to name the facts behind each reason code, not to quote the code, so
# each code is checked against words that name its facts.
FACT_WORDS = {
    ReasonCode.MATERIAL_DISCREPANCY: ("discrepanc", "disclos", "speeding"),
    ReasonCode.DISQUALIFIER_DUI: ("dui", "driving while intoxicated", "intoxicat"),
}


def _codes_without_their_facts(result: RecommendationResult) -> list[ReasonCode]:
    rationale = result.decision.rationale.lower()
    return [
        code
        for code in result.decision.reason_codes
        if not any(word in rationale for word in FACT_WORDS[code])
    ]


@pytest.mark.slow
@pytest.mark.eval
def test_real_recommendation_rationale_names_the_facts_behind_each_reason_code(
    real_llm: LLMClient,
):
    # REFER_INPUTS refers for one undisclosed speeding ticket (MATERIAL_DISCREPANCY).
    assert _codes_without_their_facts(_run(REFER_INPUTS, llm=real_llm)) == []
