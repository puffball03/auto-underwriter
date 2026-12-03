"""Node adapters: thin wrappers that connect an agent to the graph and the shared store.

Each node selects its agent's input slice from state, calls the agent inside an ``agent_span``
(the record the course trace format is built from), writes the result back to the case record
and upserts the ``cases`` row. An agent that fails after its retries never raises out of the
graph: its node records an ``AgentError``, sets ``status = needs_review`` and saves the row, so
every result produced before the failure stays on the record.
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
from underwriting.domain.models import AgentError, CaseRecord, Source, Status
from underwriting.domain.reason_codes import Agent
from underwriting.graph.state import PipelineState
from underwriting.ports.clock import Clock
from underwriting.ports.llm import LLMClient
from underwriting.ports.repository import CaseRepository
from underwriting.reliability.errors import AgentFailed
from underwriting.reliability.retry import CaseBudget, RetryPolicy, with_retry
from underwriting.tracing.spans import agent_span


@dataclass(frozen=True)
class PipelineDeps:
    llm: LLMClient
    enrichment: EnrichmentPorts
    repository: CaseRepository
    clock: Clock
    sleeper: Callable[[float], None] = time.sleep
    lookback_months: int = 36
    fault_plan: FaultPlan | None = None  # the demo's FAULT_INJECTION, if any
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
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


def route_after_intake(state: PipelineState) -> str:
    """Enrichment needs a complete applicant; anything else leaves for review.

    For now an incomplete or failed intake ends the run; the recommendation and escalation
    nodes (UW-25, UW-26) take over these cases.
    """
    if state.case.applicant is None or state.case.errors:
        return END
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
            lookback_months=deps.lookback_months,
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
