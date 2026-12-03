"""Graph assembly and the one entry point that runs a case.

```text
START → intake ─┬─ enrichment → eligibility_gate ─┬─ risk_scoring → recommendation → END
                │                                 └─ (deny, MVR or VIN not found) ──┘
                └─ (missing required field) ─────────────────────────────────→ recommendation

any agent that fails after its retries ──→ escalation (escalate_to_human) → END
```

Graph, node and router spans come from LangGraph's built-in tracing
(langsmith in OTel-only mode, configured by ``tracing.setup``); agent spans come from the node
adapters.
"""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from underwriting.domain.models import CaseRecord, RawApplication
from underwriting.graph.nodes import (
    ESCALATION,
    PipelineDeps,
    eligibility_node,
    enrichment_node,
    escalation_node,
    intake_node,
    recommendation_node,
    risk_scoring_node,
    route_after_eligibility,
    route_after_enrichment,
    route_after_intake,
    route_after_recommendation,
    route_after_risk_scoring,
)
from underwriting.graph.state import PipelineState


def build_graph(deps: PipelineDeps) -> CompiledStateGraph:
    def intake(state: PipelineState) -> dict[str, object]:
        return intake_node(state, deps)

    def enrichment(state: PipelineState) -> dict[str, object]:
        return enrichment_node(state, deps)

    def eligibility_gate(state: PipelineState) -> dict[str, object]:
        return eligibility_node(state, deps)

    def risk_scoring(state: PipelineState) -> dict[str, object]:
        return risk_scoring_node(state, deps)

    def recommendation(state: PipelineState) -> dict[str, object]:
        return recommendation_node(state, deps)

    def escalation(state: PipelineState) -> dict[str, object]:
        return escalation_node(state, deps)

    graph = StateGraph(PipelineState)
    graph.add_node("intake", intake)
    graph.add_node("enrichment", enrichment)
    graph.add_node("eligibility_gate", eligibility_gate)
    graph.add_node("risk_scoring", risk_scoring)
    graph.add_node("recommendation", recommendation)
    graph.add_node(ESCALATION, escalation)

    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake", route_after_intake, ["enrichment", "recommendation", ESCALATION]
    )
    graph.add_conditional_edges(
        "enrichment", route_after_enrichment, ["eligibility_gate", ESCALATION]
    )
    graph.add_conditional_edges(
        "eligibility_gate", route_after_eligibility, ["risk_scoring", "recommendation"]
    )
    graph.add_conditional_edges(
        "risk_scoring", route_after_risk_scoring, ["recommendation", ESCALATION]
    )
    graph.add_conditional_edges("recommendation", route_after_recommendation, [ESCALATION, END])
    graph.add_edge(ESCALATION, END)
    return graph.compile()


def run_case(raw: RawApplication, deps: PipelineDeps) -> CaseRecord:
    """Create the case row, run the graph, and return the final case record."""
    case = CaseRecord(case_id=raw.case_id)
    deps.repository.save(case)
    state = PipelineState(case=case, raw=raw, budget_started_at=deps.clock.monotonic())
    final = build_graph(deps).invoke(state)
    return PipelineState.model_validate(final).case
