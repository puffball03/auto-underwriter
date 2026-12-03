"""Course-format exporter: one record per agent span, built from the span tree beneath it.

langsmith does not export spans in end order, so the exporter only collects spans as they arrive
and builds records on demand (after ``TracingHandle.flush()``). Each record keeps the course's
seven fields first and unchanged, then adds the audit fields. Tokens and LiteLLM's cost sum every
LLM call under the agent, failed attempts included, because failed attempts are billed.
"""

import json
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import StatusCode

COURSE_FIELDS = (
    "step",
    "agent",
    "input",
    "output",
    "duration_ms",
    "tokens_used",
    "timestamp",
)

# Agent span name → course step. Spans with any other name are not steps.
AGENT_STEPS = {
    "intake_agent": "intake",
    "enrichment_agent": "enrichment",
    "eligibility": "eligibility",
    "risk_scoring_agent": "risk_assessment",
    "recommendation_agent": "recommendation",
    "escalate_to_human": "escalation",
}

_META = "langsmith.metadata."


def _attributes(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def _json(span: ReadableSpan, key: str) -> Any:
    raw = _attributes(span).get(key)
    return json.loads(raw) if isinstance(raw, str) else None


def _unwrap(value: Any, key: str | None = None) -> Any:
    """langsmith wraps inputs under the argument name and bare outputs under "output"."""
    if isinstance(value, dict) and len(value) == 1 and (key is None or key in value):
        return next(iter(value.values()))
    return value


def _is_llm(span: ReadableSpan) -> bool:
    return _attributes(span).get("langsmith.span.kind") == "llm"


def _is_attempt(span: ReadableSpan) -> bool:
    return span.name.endswith(".attempt")


def _tokens(span: ReadableSpan) -> tuple[int, int]:
    attributes = _attributes(span)
    if "gen_ai.usage.input_tokens" in attributes:
        return (
            int(attributes["gen_ai.usage.input_tokens"]),
            int(attributes.get("gen_ai.usage.output_tokens", 0)),
        )
    # A call that failed validation has no output, so usage only survives as metadata.
    usage = _json(span, f"{_META}usage_metadata") or {}
    return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))


def _timestamp(nanoseconds: int) -> str:
    return datetime.fromtimestamp(nanoseconds / 1e9, UTC).isoformat().replace("+00:00", "Z")


def _end(span: ReadableSpan) -> int:
    return span.end_time or 0


class CourseFormatSpanExporter(SpanExporter):
    def __init__(self) -> None:
        self._spans: list[ReadableSpan] = []
        self._lock = threading.Lock()

    # ---------- SpanExporter ----------
    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self._lock:
            self._spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True

    # ---------- records ----------
    def records(self, case_id: str) -> list[dict[str, Any]]:
        with self._lock:
            spans = list(self._spans)
        children: dict[int, list[ReadableSpan]] = {}
        for span in spans:
            if span.parent is not None:
                children.setdefault(span.parent.span_id, []).append(span)
        agents = sorted(
            (
                span
                for span in spans
                if span.name in AGENT_STEPS and _attributes(span).get(f"{_META}case_id") == case_id
            ),
            key=lambda span: span.start_time or 0,
        )
        return [self._record(agent, children) for agent in agents]

    def _record(
        self, agent: ReadableSpan, children: dict[int, list[ReadableSpan]]
    ) -> dict[str, Any]:
        descendants = _descendants(agent, children)
        llm_calls = sorted((span for span in descendants if _is_llm(span)), key=_end)
        attempts = _counted_attempts(agent, descendants, children)
        last_attempt = attempts[-1] if attempts else None
        error_type = _attributes(last_attempt).get(f"{_META}error_type") if last_attempt else None
        tokens = [_tokens(span) for span in llm_calls]
        tokens_in = sum(count for count, _ in tokens)
        tokens_out = sum(count for _, count in tokens)
        litellm_costs = [
            float(cost)
            for span in llm_calls
            if (cost := _attributes(span).get(f"{_META}litellm_cost_usd")) is not None
        ]
        last_llm = _attributes(llm_calls[-1]) if llm_calls else {}
        context = agent.get_span_context()
        start, end = agent.start_time or 0, agent.end_time or 0
        return {
            # the course's seven fields, first and unchanged
            "step": AGENT_STEPS[agent.name],
            "agent": agent.name,
            "input": _unwrap(_json(agent, "gen_ai.prompt")),
            "output": _unwrap(_json(agent, "gen_ai.completion"), "output"),
            "duration_ms": (end - start) / 1e6,
            "tokens_used": tokens_in + tokens_out,
            "timestamp": _timestamp(start),
            # audit fields
            "trace_id": format(context.trace_id, "032x") if context else None,
            "span_id": format(context.span_id, "016x") if context else None,
            "parent_span_id": format(agent.parent.span_id, "016x") if agent.parent else None,
            "case_id": _attributes(agent).get(f"{_META}case_id"),
            "attempt": (
                int(_attributes(last_attempt).get(f"{_META}retry.attempt", 1))
                if last_attempt
                else 1
            ),
            "attempts_total": len(attempts) or 1,
            # A failed final attempt means the step failed, even if the agent span ended OK
            # because the node caught the failure (seen on live LiteLLM rejections).
            "status": "error"
            if agent.status.status_code is StatusCode.ERROR or error_type
            else "ok",
            "error_type": error_type,
            "model": last_llm.get("gen_ai.request.model"),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": None,  # from config/pricing.yaml once UW-23 lands
            "litellm_cost_usd": sum(litellm_costs) if litellm_costs else None,
            "prompt_version": last_llm.get(f"{_META}prompt_version"),
        }

    # ---------- output ----------
    def write(self, case_id: str, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{case_id}.jsonl"
        lines = [json.dumps(record) for record in self.records(case_id)]
        path.write_text("".join(f"{line}\n" for line in lines))
        return path

    def summary_table(self, case_id: str) -> str:
        records = self.records(case_id)
        rows = [_row(record) for record in records]
        steps = {record["step"] for record in records}
        if "risk_assessment" not in steps and _denied(records):
            # Risk scoring was skipped by the deny branch: say so, never invent a span.
            rows.insert(_after_eligibility(records), "risk_scoring: not run (deny)")
        header = (
            f"{'step':<16} {'agent':<22} {'att':>3} {'status':<6} {'ms':>9} "
            f"{'tokens':>7} {'cost':>9} {'litellm':>9}"
        )
        return "\n".join([f"Case {case_id}", header, "-" * len(header), *rows])


def _descendants(span: ReadableSpan, children: dict[int, list[ReadableSpan]]) -> list[ReadableSpan]:
    context = span.get_span_context()
    found: list[ReadableSpan] = []
    pending = list(children.get(context.span_id, [])) if context else []
    while pending:
        child = pending.pop()
        found.append(child)
        child_context = child.get_span_context()
        if child_context:
            pending.extend(children.get(child_context.span_id, []))
    return found


def _counted_attempts(
    agent: ReadableSpan,
    descendants: list[ReadableSpan],
    children: dict[int, list[ReadableSpan]],
) -> list[ReadableSpan]:
    """The attempts that made an LLM call; else the agent's direct attempts (lookups)."""
    attempts = [span for span in descendants if _is_attempt(span)]
    with_llm = [
        attempt
        for attempt in attempts
        if any(_is_llm(span) for span in _descendants(attempt, children))
    ]
    context = agent.get_span_context()
    direct = [
        attempt
        for attempt in attempts
        if context and attempt.parent and attempt.parent.span_id == context.span_id
    ]
    return sorted(with_llm or direct, key=_end)


def _denied(records: list[dict[str, Any]]) -> bool:
    for record in records:
        output = record["output"]
        if record["step"] == "recommendation" and isinstance(output, dict):
            decision = output.get("decision")
            if isinstance(decision, dict) and decision.get("outcome") == "deny":
                return True
    return False


def _after_eligibility(records: list[dict[str, Any]]) -> int:
    steps = [record["step"] for record in records]
    return steps.index("eligibility") + 1 if "eligibility" in steps else len(steps)


def _money(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _row(record: dict[str, Any]) -> str:
    return (
        f"{record['step']:<16} {record['agent']:<22} {record['attempts_total']:>3} "
        f"{record['status']:<6} {record['duration_ms']:>9.1f} {record['tokens_used']:>7} "
        f"{_money(record['cost_usd']):>9} {_money(record['litellm_cost_usd']):>9}"
    )
