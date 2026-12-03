"""Node adapters: thin wrappers that connect an agent to the graph and the shared store.

Each node selects its agent's input slice from state, calls the agent inside an ``agent_span``
(the record the course trace format is built from), writes the result back to the case record
and upserts the ``cases`` row. An agent that fails after its retries never raises out of the
graph: its node records an ``AgentError``, sets ``status = needs_review`` and saves the row, so
every result produced before the failure stays on the record, and the router sends the case to
``escalate_to_human``.
"""

import time
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass, field

from langgraph.graph import END

from underwriting.adapters.fault_injection import (
    FaultInjectingLLMClient,
    FaultInjectingLookup,
    FaultPlan,
)
from underwriting.agents.enrichment import EnrichmentOutput, EnrichmentPorts, enrichment_agent
from underwriting.agents.intake import IntakeResult, intake_agent
from underwriting.agents.recommendation import PROMPT_VERSION as RECOMMENDATION_PROMPT
from underwriting.agents.recommendation import RecommendationResult, recommendation_agent
from underwriting.agents.risk_scoring import RiskScoringResult, risk_scoring_agent
from underwriting.domain.checklist import build_checklist
from underwriting.domain.decision_policy import PolicyInputs, decide
from underwriting.domain.eligibility import assess_eligibility
from underwriting.domain.models import (
    AgentError,
    CaseRecord,
    Decision,
    EligibilityResult,
    GuardOutcome,
    Outcome,
    Source,
    Status,
)
from underwriting.domain.points import PointsSchedule
from underwriting.domain.reason_codes import Agent
from underwriting.domain.scoring import TierConfig
from underwriting.graph.state import PipelineState
from underwriting.ports.clock import Clock
from underwriting.ports.llm import LLMClient
from underwriting.ports.repository import CaseRepository, DecisionAudit, Referral
from underwriting.reliability.errors import AgentFailed
from underwriting.reliability.retry import CaseBudget, RetryPolicy, full_jitter, with_retry
from underwriting.tracing.spans import agent_span


@dataclass(frozen=True)
class PipelineDeps:
    llm: LLMClient
    enrichment: EnrichmentPorts
    repository: CaseRepository
    clock: Clock
    schedule: PointsSchedule  # config/nj_points.yaml
    tier_config: TierConfig  # config/tier_weights.yaml
    sleeper: Callable[[float], None] = time.sleep
    fault_plan: FaultPlan | None = None  # the demo's FAULT_INJECTION, if any
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    jitter: Callable[[float], float] = full_jitter  # backoff jitter; tests pin it
    executor: Executor | None = None  # for enrichment's parallel lookups

    def llm_for(self, agent: Agent, case_id: str) -> LLMClient:
        if self.fault_plan is None:
            return self.llm
        return FaultInjectingLLMClient(self.llm, self.fault_plan, agent=agent, case_id=case_id)

    def enrichment_for(self, case_id: str) -> EnrichmentPorts:
        if self.fault_plan is None:
            return self.enrichment
        plan = self.fault_plan
        return EnrichmentPorts(
            mvr=FaultInjectingLookup(self.enrichment.mvr, plan, source=Source.MVR, case_id=case_id),
            claims=FaultInjectingLookup(
                self.enrichment.claims, plan, source=Source.CLAIMS, case_id=case_id
            ),
            vin=FaultInjectingLookup(self.enrichment.vin, plan, source=Source.VIN, case_id=case_id),
        )

    def budget(self, state: PipelineState) -> CaseBudget:
        return CaseBudget(self.clock, started_at=state.budget_started_at)


def _failed(case: CaseRecord, failure: AgentFailed) -> CaseRecord:
    error = AgentError(
        agent=failure.agent,
        error_type=failure.error_type,
        attempts=failure.attempts,
        budget_exceeded=failure.budget_exceeded,
        reason_codes=failure.reason_codes,
        message=str(failure.last_error or failure),
    )
    return case.model_copy(update={"errors": [*case.errors, error], "status": Status.NEEDS_REVIEW})


# ---------- intake ----------
def intake_node(state: PipelineState, deps: PipelineDeps) -> dict[str, object]:
    case_id = state.case.case_id

    @agent_span("intake_agent", case_id=case_id)
    def run(raw: dict[str, object]) -> IntakeResult:
        return with_retry(
            lambda attempt: intake_agent(
                state.raw, deps.llm_for(Agent.INTAKE, case_id), attempt=attempt
            ),
            agent=Agent.INTAKE,
            budget=deps.budget(state),
            sleeper=deps.sleeper,
            policy=deps.retry_policy,
            jitter=deps.jitter,
        )

    try:
        result = run(state.raw.model_dump(mode="json"))
    except AgentFailed as failure:
        case = _failed(state.case, failure)
    else:
        case = state.case.model_copy(
            update={
                "applicant": result.applicant,
                "missing_fields": result.missing_fields,
                "missing_optional_fields": result.missing_optional_fields,
            }
        )
    deps.repository.save(case)
    return {"case": case}


ESCALATION = "escalation"  # the escalate_to_human node


def route_after_intake(state: PipelineState) -> str:
    """A failed agent escalates; missing fields refer through recommendation."""
    if state.case.errors:
        return ESCALATION
    if state.case.applicant is None:
        return "recommendation"  # MISSING_REQUIRED_FIELD: nothing downstream can be trusted
    return "enrichment"


# ---------- enrichment ----------
def enrichment_node(state: PipelineState, deps: PipelineDeps) -> dict[str, object]:
    case_id = state.case.case_id
    applicant = state.case.applicant
    if applicant is None:
        raise ValueError("enrichment needs the applicant; route_after_intake guards this")

    # Called directly, not through with_retry: the agent retries each lookup itself.
    @agent_span("enrichment_agent", case_id=case_id)
    def run(applicant_slice: dict[str, object]) -> EnrichmentOutput:
        return enrichment_agent(
            applicant,
            application_date=state.raw.application_date,
            lookback_months=deps.schedule.lookback_months,
            ports=deps.enrichment_for(case_id),
            llm=deps.llm_for(Agent.ENRICHMENT, case_id),
            budget=deps.budget(state),
            sleeper=deps.sleeper,
            policy=deps.retry_policy,
            executor=deps.executor,
        )

    try:
        output = run(applicant.model_dump(mode="json"))
    except AgentFailed as failure:
        case = _failed(state.case, failure)
        deps.repository.save(case)
        return {"case": case}
    case = state.case.model_copy(
        update={"enrichment": output.enrichment, "discrepancies": output.discrepancies}
    )
    deps.repository.save(case)
    return {"case": case, "histories": output.histories}


def route_after_enrichment(state: PipelineState) -> str:
    return ESCALATION if state.case.errors else "eligibility_gate"


# ---------- eligibility (code, not an agent) ----------
def eligibility_node(state: PipelineState, deps: PipelineDeps) -> dict[str, object]:
    case = state.case
    applicant = case.applicant
    if applicant is None:
        raise ValueError("eligibility needs the applicant; route_after_intake guards this")
    # A driver whose MVR was not found has no history: there is nothing sound to assess, and
    # the decision policy refers MVR_NOT_FOUND without an eligibility result.
    complete = len(state.histories) == len(applicant.drivers)

    @agent_span("eligibility", case_id=case.case_id)
    def run(histories: list[dict[str, object]]) -> EligibilityResult | None:
        if not complete:
            return None
        return assess_eligibility(
            state.histories,
            application_date=state.raw.application_date,
            schedule=deps.schedule,
        )

    eligibility = run([history.model_dump(mode="json") for history in state.histories])
    case = case.model_copy(update={"eligibility": eligibility})
    deps.repository.save(case)
    return {"case": case}


def route_after_eligibility(state: PipelineState) -> str:
    """Risk scoring never runs on a deny, or without the records it scores."""
    case = state.case
    eligibility = case.eligibility
    vehicle = case.enrichment.vehicle if case.enrichment else None
    if eligibility is None or eligibility.guard_outcome is GuardOutcome.DENY or vehicle is None:
        return "recommendation"
    return "risk_scoring"


# ---------- risk scoring ----------
def risk_scoring_node(state: PipelineState, deps: PipelineDeps) -> dict[str, object]:
    case = state.case
    applicant, enrichment, eligibility = case.applicant, case.enrichment, case.eligibility
    if applicant is None or enrichment is None or eligibility is None:
        raise ValueError("risk scoring needs intake, enrichment and eligibility results")

    @agent_span("risk_scoring_agent", case_id=case.case_id)
    def run(state_slice: dict[str, object]) -> RiskScoringResult:
        return with_retry(
            lambda attempt: risk_scoring_agent(
                applicant,
                enrichment=enrichment,
                eligibility=eligibility,
                application_date=state.raw.application_date,
                config=deps.tier_config,
                llm=deps.llm_for(Agent.RISK_SCORING, case.case_id),
                attempt=attempt,
            ),
            agent=Agent.RISK_SCORING,
            budget=deps.budget(state),
            sleeper=deps.sleeper,
            policy=deps.retry_policy,
            jitter=deps.jitter,
        )

    state_slice: dict[str, object] = {
        "applicant": applicant.model_dump(mode="json"),
        "enrichment": enrichment.model_dump(mode="json"),
        "eligibility": eligibility.model_dump(mode="json"),
    }
    try:
        result = run(state_slice)
    except AgentFailed as failure:
        case = _failed(case, failure)
    else:
        case = case.model_copy(update={"risk": result.risk})
    deps.repository.save(case)
    return {"case": case}


def route_after_risk_scoring(state: PipelineState) -> str:
    return ESCALATION if state.case.errors else "recommendation"


# ---------- recommendation ----------
def _policy_inputs(case: CaseRecord) -> PolicyInputs:
    enrichment = case.enrichment
    vehicle = enrichment.vehicle if enrichment else None
    return PolicyInputs(
        missing_required_fields=case.missing_fields,
        missing_optional_fields=case.missing_optional_fields,
        not_found=enrichment.not_found if enrichment else frozenset(),
        claims_unavailable=enrichment is not None and Source.CLAIMS in enrichment.unavailable,
        eligibility=case.eligibility,
        discrepancies=case.discrepancies,
        risk=case.risk,
        vehicle_value_usd=vehicle.value_usd if vehicle else None,
    )


def _completed_steps(case: CaseRecord) -> list[str]:
    failed = {error.agent.value for error in case.errors}
    done = {
        "intake": "intake" not in failed,
        "enrichment": case.enrichment is not None,
        "eligibility": case.eligibility is not None,
        "risk_scoring": case.risk is not None,
    }
    return [step for step, finished in done.items() if finished and step not in failed]


def _missing_data(case: CaseRecord) -> list[str]:
    enrichment = case.enrichment
    not_found = sorted(enrichment.not_found) if enrichment else []
    unavailable = sorted(enrichment.unavailable) if enrichment else []
    return [
        *case.missing_fields,
        *(f"{source} record (not found)" for source in not_found),
        *(f"{source} record (unavailable)" for source in unavailable),
    ]


def recommendation_node(state: PipelineState, deps: PipelineDeps) -> dict[str, object]:
    case = state.case
    inputs = _policy_inputs(case)
    completed, missing = _completed_steps(case), _missing_data(case)

    @agent_span("recommendation_agent", case_id=case.case_id)
    def run(policy_inputs: dict[str, object]) -> RecommendationResult:
        return with_retry(
            lambda attempt: recommendation_agent(
                inputs,
                completed_steps=completed,
                missing_data=missing,
                llm=deps.llm_for(Agent.RECOMMENDATION, case.case_id),
                attempt=attempt,
            ),
            agent=Agent.RECOMMENDATION,
            budget=deps.budget(state),
            sleeper=deps.sleeper,
            policy=deps.retry_policy,
            jitter=deps.jitter,
        )

    try:
        result = run(inputs.model_dump(mode="json"))
    except AgentFailed as failure:
        case = _failed(case, failure)
        deps.repository.save(case)
        return {"case": case}

    decision = result.decision
    case = case.model_copy(update={"decision": decision, "status": Status.COMPLETED})
    deps.repository.save(case)
    deps.repository.record_decision(
        DecisionAudit(
            case_id=case.case_id,
            outcome=decision.outcome,
            tier=decision.tier,
            risk_score=decision.risk_score,
            reason_codes=decision.reason_codes,
            model=result.model,
            prompt_version=RECOMMENDATION_PROMPT,
            decided_at=deps.clock.now(),
        )
    )
    if decision.outcome is Outcome.REFER:
        # A refer means a human decides: every one goes on the review queue.
        deps.repository.enqueue_referral(
            Referral(
                case_id=case.case_id,
                reason_codes=decision.reason_codes,
                checklist=decision.reviewer_checklist,
                completed_steps=completed,
                missing_data=missing,
            )
        )
    return {"case": case}


def route_after_recommendation(state: PipelineState) -> str:
    return ESCALATION if state.case.errors else END


# ---------- escalation (code, never a model) ----------
def _escalation_rationale(errors: list[AgentError]) -> str:
    failures = "; ".join(
        f"the {error.agent.value.replace('_', ' ')} step failed after {error.attempts} attempts"
        f" ({error.error_type.value.replace('_', ' ') if error.error_type else 'no attempt'})"
        for error in errors
    )
    budget = (
        " The case also ran out of its processing time budget."
        if any(error.budget_exceeded for error in errors)
        else ""
    )
    return f"Escalated to a human reviewer: {failures}.{budget}"


def escalation_node(state: PipelineState, deps: PipelineDeps) -> dict[str, object]:
    """Turn a failed agent into a clearly flagged refer, written by code.

    The reasoning model has no fallback: a different model must not quietly make the decision,
    so nothing here calls an LLM. The decision policy still assembles the reason codes (the
    agent's ESCALATED_* code first, then BUDGET_EXCEEDED, then anything else already known).
    """
    case = state.case
    escalations = list(dict.fromkeys(code for error in case.errors for code in error.reason_codes))
    inputs = _policy_inputs(case).model_copy(update={"escalations": escalations})
    completed = _completed_steps(case)
    missing = [*_missing_data(case), *(f"{error.agent.value} result" for error in case.errors)]

    @agent_span("escalate_to_human", case_id=case.case_id)
    def run(errors: list[dict[str, object]]) -> Decision:
        policy = decide(inputs)
        checklist = build_checklist(
            reason_codes=policy.reason_codes,
            discrepancies=inputs.discrepancies,
            completed_steps=completed,
            missing_data=missing,
        )
        return Decision(
            outcome=policy.outcome,
            tier=policy.tier,
            risk_score=policy.risk_score,
            reason_codes=policy.reason_codes,
            rationale=_escalation_rationale(case.errors),
            reviewer_checklist=checklist.items,
        )

    decision = run([error.model_dump(mode="json") for error in case.errors])
    case = case.model_copy(update={"decision": decision, "status": Status.COMPLETED})
    deps.repository.save(case)
    deps.repository.record_decision(
        DecisionAudit(
            case_id=case.case_id,
            outcome=decision.outcome,
            tier=decision.tier,
            risk_score=decision.risk_score,
            reason_codes=decision.reason_codes,
            model=None,  # written by code
            prompt_version=None,
            decided_at=deps.clock.now(),
        )
    )
    deps.repository.enqueue_referral(
        Referral(
            case_id=case.case_id,
            reason_codes=decision.reason_codes,
            checklist=decision.reviewer_checklist,
            completed_steps=completed,
            missing_data=missing,
        )
    )
    return {"case": case}
