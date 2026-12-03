from underwriting.domain.reason_codes import Agent, FailureKind, ReasonCode
from underwriting.reliability.errors import AgentFailed, ServerError


# ---------- ServerError ----------
def test_server_error_keeps_status_code():
    assert ServerError(503, "unavailable").status_code == 503


# ---------- AgentFailed ----------
def test_agent_failed_reason_codes_name_agent_and_kind():
    failed = AgentFailed(
        Agent.RISK_SCORING,
        FailureKind.TIMEOUT,
        attempts=3,
        last_error=TimeoutError("slow"),
        budget_exceeded=False,
    )

    assert failed.reason_codes == [ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT]


def test_agent_failed_budget_exceeded_puts_budget_code_after_cause():
    failed = AgentFailed(
        Agent.RISK_SCORING,
        FailureKind.TIMEOUT,
        attempts=1,
        last_error=TimeoutError("slow"),
        budget_exceeded=True,
    )

    assert failed.reason_codes == [
        ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT,
        ReasonCode.BUDGET_EXCEEDED,
    ]


def test_agent_failed_budget_spent_before_any_attempt_has_budget_code_only():
    failed = AgentFailed(
        Agent.RECOMMENDATION,
        None,
        attempts=0,
        last_error=None,
        budget_exceeded=True,
    )

    assert failed.reason_codes == [ReasonCode.BUDGET_EXCEEDED]


def test_agent_failed_message_names_agent_and_kind():
    failed = AgentFailed(
        Agent.INTAKE,
        FailureKind.RATE_LIMIT,
        attempts=3,
        last_error=TimeoutError("slow"),
        budget_exceeded=False,
    )

    assert "intake failed after 3 attempts: rate_limit" in str(failed)
