"""Course-format exporter: one record per agent span, built from the span tree beneath it.

langsmith does not export spans in end order, so the exporter only collects spans as they arrive
and builds records on demand (after ``TracingHandle.flush()``). Each record keeps the course's
seven fields first and unchanged, then adds the audit fields. Tokens and cost sum every LLM call
under the agent, failed attempts included, because failed attempts are billed. ``cost_usd`` is ours,
priced call by call from ``config/pricing.yaml``; ``litellm_cost_usd`` is LiteLLM's figure, kept
only to compare against.
"""

import json
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import StatusCode

from underwriting.tracing.cost import PricingTable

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


def _rounded(value: float | None) -> float | None:
    """Ten decimals: removes float noise such as 0.00021099999999999998 from the JSONL."""
    return None if value is None else round(value, 10)


def format_usd_difference(value: float | None) -> str:
    """A signed six-decimal difference; float noise around zero prints as +0.000000."""
    if value is None:
        return "-"
    return f"{round(value, 6) + 0.0:+.6f}"  # + 0.0 turns -0.0 into 0.0


def _total(values: Iterable[float | None]) -> float | None:
    """Sum of the known values; None when there are none."""
    known = [value for value in values if value is not None]
    return sum(known) if known else None


@dataclass(frozen=True)
class CaseCost:
    cost_usd: float | None  # ours, from config/pricing.yaml: the source of truth
    litellm_cost_usd: float | None  # LiteLLM's reported figure, for comparison
    difference_usd: float | None  # ours minus LiteLLM's


def _timestamp(nanoseconds: int) -> str:
    return datetime.fromtimestamp(nanoseconds / 1e9, UTC).isoformat().replace("+00:00", "Z")


def _end(span: ReadableSpan) -> int:
    return span.end_time or 0


class CourseFormatSpanExporter(SpanExporter):
    def __init__(self, pricing: PricingTable | None = None) -> None:
        self._pricing = pricing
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
        # The highest attempt reached, not the number of attempt spans: an agent with no LLM
        # call runs its lookups in parallel, each its own with_retry, so three first-try
        # lookups are attempt 1 three times (seen live on APP-0001 enrichment).
        highest_attempt = max(
            (int(_attributes(attempt).get(f"{_META}retry.attempt", 1)) for attempt in attempts),
            default=1,
        )
        error_type = _attributes(last_attempt).get(f"{_META}error_type") if last_attempt else None
        tokens = [_tokens(span) for span in llm_calls]
        tokens_in = sum(count for count, _ in tokens)
        tokens_out = sum(count for _, count in tokens)
        litellm_costs = [
            float(cost)
            for span in llm_calls
            if (cost := _attributes(span).get(f"{_META}litellm_cost_usd")) is not None
        ]
        cost = self._cost(llm_calls)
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
            "attempt": highest_attempt,
            "attempts_total": highest_attempt,
            # A failed final attempt means the step failed, even if the agent span ended OK
            # because the node caught the failure (seen on live LiteLLM rejections).
            "status": "error"
            if agent.status.status_code is StatusCode.ERROR or error_type
            else "ok",
            "error_type": error_type,
            "model": last_llm.get("gen_ai.request.model"),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": _rounded(cost),
            "litellm_cost_usd": _rounded(sum(litellm_costs) if litellm_costs else None),
            "prompt_version": last_llm.get(f"{_META}prompt_version"),
            # Each attempt in start order: the Part 5 evidence of retry, then recover or escalate.
            "attempts": [
                _attempt_entry(attempt)
                for attempt in sorted(attempts, key=lambda span: span.start_time or 0)
            ],
        }

    def _cost(self, llm_calls: list[ReadableSpan]) -> float | None:
        """Our cost: each call priced on its own (long-context tiers are per request).

        None when there was no LLM call, no pricing table, or any call's model is unpriced, so a
        partial figure is never reported as the whole.
        """
        if self._pricing is None or not llm_calls:
            return None
        costs: list[float] = []
        for span in llm_calls:
            tokens_in, tokens_out = _tokens(span)
            model = _attributes(span).get("gen_ai.request.model")
            cost = self._pricing.cost(
                str(model) if model is not None else None,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
            )
            if cost is None:
                return None
            costs.append(cost)
        return sum(costs)

    def case_cost(self, case_id: str) -> CaseCost:
        records = self.records(case_id)
        ours = _total(record["cost_usd"] for record in records)
        theirs = _total(record["litellm_cost_usd"] for record in records)
        difference = ours - theirs if ours is not None and theirs is not None else None
        return CaseCost(cost_usd=ours, litellm_cost_usd=theirs, difference_usd=difference)

    # ---------- output ----------
    def write(self, case_id: str, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{case_id}.jsonl"
        lines = [json.dumps(record) for record in self.records(case_id)]
        path.write_text("".join(f"{line}\n" for line in lines))
        return path

    def summary_table(self, case_id: str) -> str:
        records = self.records(case_id)
        groups = [[_row(record), *_attempt_rows(record)] for record in records]
        steps = {record["step"] for record in records}
        if "risk_assessment" not in steps and _denied(records):
            # Risk scoring was skipped by the deny branch: say so, never invent a span.
            groups.insert(_after_eligibility(records), ["risk_scoring: not run (deny)"])
        rows = [row for group in groups for row in group]
        header = (
            f"{'step':<16} {'agent':<22} {'att':>3} {'status':<6} {'ms':>9} "
            f"{'tokens':>7} {'cost':>9} {'litellm':>9}"
        )
        rule = "-" * len(header)
        cost = self.case_cost(case_id)
        tokens = sum(record["tokens_used"] for record in records)
        total = (
            f"{'total':<16} {'':<22} {'':>3} {'':<6} {'':>9} {tokens:>7} "
            f"{_money(cost.cost_usd):>9} {_money(cost.litellm_cost_usd):>9}"
        )
        difference = format_usd_difference(cost.difference_usd)
        footer = [total, f"difference (ours - litellm): {difference}"]
        if (pricing := self._pricing) is not None:
            footer.append(f"pricing as of {pricing.as_of.isoformat()} ({pricing.source})")
        return "\n".join([f"Case {case_id}", header, rule, *rows, rule, *footer])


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
    """The retry sequence that made the LLM call; else the agent's direct attempts (lookups).

    Lookup and LLM attempts share a span name (``enrichment.attempt``), so the LLM sequence is
    found by time: it opens at the latest attempt 1 starting no later than the first attempt
    that called the LLM, and runs to the end. Attempts that failed before calling the LLM (an
    injected timeout, seen live on APP-0008) stay in; earlier lookups stay out, because the
    mapping call starts only after every lookup has finished.
    """
    attempts = [span for span in descendants if _is_attempt(span)]
    with_llm = [
        attempt
        for attempt in attempts
        if any(_is_llm(span) for span in _descendants(attempt, children))
    ]
    if with_llm:
        first_llm = min(with_llm, key=_start)
        openers = [
            attempt
            for attempt in attempts
            if _attempt_number(attempt) == 1 and _start(attempt) <= _start(first_llm)
        ]
        opened = _start(max(openers, key=_start, default=first_llm))
        return sorted((attempt for attempt in attempts if _start(attempt) >= opened), key=_end)
    context = agent.get_span_context()
    direct = [
        attempt
        for attempt in attempts
        if context and attempt.parent and attempt.parent.span_id == context.span_id
    ]
    return sorted(direct, key=_end)


def _start(span: ReadableSpan) -> int:
    return span.start_time or 0


def _attempt_number(span: ReadableSpan) -> int:
    return int(_attributes(span).get(f"{_META}retry.attempt", 1))


def _attempt_entry(span: ReadableSpan) -> dict[str, Any]:
    attributes = _attributes(span)
    error_type = attributes.get(f"{_META}error_type")
    failed = span.status.status_code is StatusCode.ERROR or error_type is not None
    return {
        "name": span.name,
        "attempt": int(attributes.get(f"{_META}retry.attempt", 1)),
        "status": "error" if failed else "ok",
        "error_type": error_type,
        "duration_ms": ((span.end_time or 0) - (span.start_time or 0)) / 1e6,
        "backoff_ms": float(attributes.get(f"{_META}retry.backoff_ms", 0.0)),
    }


def _attempt_rows(record: dict[str, Any]) -> list[str]:
    """One indented line per attempt, only under a step that needed more than one."""
    if record["attempts_total"] <= 1:
        return []
    rows: list[str] = []
    for entry in record["attempts"]:
        mark = "✗" if entry["status"] == "error" else "✓"
        backoff = f"  after {entry['backoff_ms']:.0f} ms backoff" if entry["backoff_ms"] else ""
        rows.append(
            f"  {entry['name']} {entry['attempt']} {mark} {entry['error_type'] or 'ok'}"
            f"  {entry['duration_ms']:.1f} ms{backoff}"
        )
    return rows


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
    # Six decimals: a Haiku call costs about $0.0005, which four would round away.
    return "-" if value is None else f"{value:.6f}"


def _row(record: dict[str, Any]) -> str:
    return (
        f"{record['step']:<16} {record['agent']:<22} {record['attempts_total']:>3} "
        f"{record['status']:<6} {record['duration_ms']:>9.1f} {record['tokens_used']:>7} "
        f"{_money(record['cost_usd']):>9} {_money(record['litellm_cost_usd']):>9}"
    )
