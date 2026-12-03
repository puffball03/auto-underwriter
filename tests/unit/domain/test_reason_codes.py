import pytest

from underwriting.domain.reason_codes import Agent, FailureKind, ReasonCode

# Codes the plan's decision precedence, refer triggers and failure table rely on by name.
REQUIRED_CODES = [
    "MISSING_REQUIRED_FIELD",
    "MATERIAL_DISCREPANCY",
    "HOUSEHOLD_DRIVER_INELIGIBLE",
    "DISQUALIFIER_DUI",
    "DISQUALIFIER_LICENSE_SUSPENDED",
    "DISQUALIFIER_LICENSE_REVOKED",
    "INELIGIBLE_POINTS",
    "MVR_NOT_FOUND",
    "VIN_NOT_FOUND",
    "CLAIMS_UNAVAILABLE",
    "BUDGET_EXCEEDED",
    "LOW_CONFIDENCE",
    "HIGH_VEHICLE_VALUE",
    "NEAR_TIER_CUTOFF",
]

ESCALATION_PAIRS = [(agent, kind) for agent in Agent for kind in FailureKind]


def _pair_id(pair: tuple[Agent, FailureKind]) -> str:
    agent, kind = pair
    return f"{agent.name}-{kind.name}"


# ---------- named codes ----------
@pytest.mark.parametrize("name", REQUIRED_CODES, ids=REQUIRED_CODES)
def test_reason_code_required_code_exists(name: str):
    assert name in ReasonCode.__members__


@pytest.mark.parametrize("name", REQUIRED_CODES, ids=REQUIRED_CODES)
def test_reason_code_value_equals_its_name(name: str):
    # Values are written to traces, the audit row and the checklist, so they must be stable strings.
    assert ReasonCode[name].value == name


# ---------- escalated ----------
def test_reason_code_escalated_returns_matching_member():
    assert (
        ReasonCode.escalated(Agent.RISK_SCORING, FailureKind.TIMEOUT)
        is ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT
    )


@pytest.mark.parametrize("pair", ESCALATION_PAIRS, ids=[_pair_id(p) for p in ESCALATION_PAIRS])
def test_reason_code_escalated_covers_every_agent_and_failure_kind(
    pair: tuple[Agent, FailureKind],
):
    agent, kind = pair

    code = ReasonCode.escalated(agent, kind)

    assert code.value == f"ESCALATED_{agent.name}_{kind.name}"


def test_failure_kind_has_a_request_rejected_kind():
    # A 4xx the provider will never accept (bad deployment name, bad key) still escalates.
    assert FailureKind("request_rejected").name == "REQUEST_REJECTED"


# ---------- is_escalation ----------
def test_reason_code_is_escalation_true_for_escalated_code():
    assert ReasonCode.ESCALATED_INTAKE_SCHEMA_INVALID.is_escalation


def test_reason_code_is_escalation_false_for_business_code():
    assert not ReasonCode.MISSING_REQUIRED_FIELD.is_escalation
