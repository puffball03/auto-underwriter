"""Graph assembly and the one entry point that runs a case.

Graph, node and router spans come from LangGraph's built-in tracing (langsmith in OTel-only
mode, configured by ``tracing.setup``); agent spans come from the node adapters.
"""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from underwriting.domain.models import CaseRecord, RawApplication
from underwriting.graph.nodes import PipelineDeps, enrichment_node, intake_node, route_after_intake
from underwriting.graph.state import PipelineState


def build_graph(deps: PipelineDeps) -> CompiledStateGraph:
    def intake(state: PipelineState) -> dict[str, object]:
        return intake_node(state, deps)

    def enrichment(state: PipelineState) -> dict[str, object]:
        return enrichment_node(state, deps)

    graph = StateGraph(PipelineState)
    graph.add_node("intake", intake)
    graph.add_node("enrichment", enrichment)
    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", route_after_intake, ["enrichment", END])
    graph.add_edge("enrichment", END)
    return graph.compile()


def run_case(raw: RawApplication, deps: PipelineDeps) -> CaseRecord:
    """Create the case row, run the graph, and return the final case record."""
    case = CaseRecord(case_id=raw.case_id)
    deps.repository.save(case)
    state = PipelineState(case=case, raw=raw, budget_started_at=deps.clock.monotonic())
    final = build_graph(deps).invoke(state)
    return PipelineState.model_validate(final).case
