"""Print the Part 4 cost and latency tables (markdown) from the live traces in traces/part4/.

Usage: uv run python scripts/cost_latency.py [traces/part4]

Each run-N/ folder holds one <case>.jsonl per case, written by `underwrite run --live`. The path
(approve, deny, refer) of each case comes from fixtures/applications/expected_outcomes.yaml; every
live run reached its catalog outcome. Latency statistics come from underwriting.tracing.latency.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from underwriting.tracing.latency import case_wall_ms, summarize

ROOT = Path(__file__).parents[1]
CATALOG = yaml.safe_load((ROOT / "fixtures/applications/expected_outcomes.yaml").read_text())
PATHS = ["approve", "deny", "refer"]
STEPS = ["intake", "enrichment", "eligibility", "risk_assessment", "recommendation"]
TIMEOUT_S = {"intake": 5.0, "enrichment": 5.0, "risk_assessment": 8.0, "recommendation": 8.0}

Record = dict[str, Any]


def load(folder: Path) -> dict[str, list[list[Record]]]:
    """Case id → one list of records per run."""
    runs: dict[str, list[list[Record]]] = defaultdict(list)
    for path in sorted(folder.glob("run-*/APP-*.jsonl")):
        runs[path.stem].append([json.loads(line) for line in path.read_text().splitlines()])
    return dict(runs)


def path_of(case_id: str) -> str:
    return CATALOG[case_id]["outcome"]


def _ms(value: float) -> str:
    return f"{value:,.0f}"


def _s(value: float) -> str:
    return f"{value / 1000:.2f}"


def _usd(value: float) -> str:
    return f"${value:.6f}"


def _cost(records: list[Record], field: str) -> float:
    return sum(record[field] or 0.0 for record in records)


def end_to_end(runs: dict[str, list[list[Record]]]) -> list[str]:
    rows = ["| Path | Runs | p50 (s) | p95 (s) | max (s) |", "| --- | ---: | ---: | ---: | ---: |"]
    by_path: dict[str, list[float]] = defaultdict(list)
    for case_id, case_runs in runs.items():
        for records in case_runs:
            by_path[path_of(case_id)].append(case_wall_ms(records))
    everything = [value for values in by_path.values() for value in values]
    for name, values in [*((p, by_path[p]) for p in PATHS), ("all", everything)]:
        stats = summarize(values)
        rows.append(f"| {name} | {stats.n} | {_s(stats.p50)} | {_s(stats.p95)} | {_s(stats.max)} |")
    return rows


def per_agent(runs: dict[str, list[list[Record]]]) -> list[str]:
    rows = [
        "| Path | Step | Runs | p50 (ms) | p95 (ms) | max (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name in PATHS:
        by_step: dict[str, list[float]] = defaultdict(list)
        for case_id, case_runs in runs.items():
            if path_of(case_id) != name:
                continue
            for records in case_runs:
                for record in records:
                    by_step[record["step"]].append(record["duration_ms"])
        for step in STEPS:
            if step not in by_step:
                rows.append(f"| {name} | {step} | 0 | not run | not run | not run |")
                continue
            stats = summarize(by_step[step])
            rows.append(
                f"| {name} | {step} | {stats.n} | {_ms(stats.p50)} | {_ms(stats.p95)} "
                f"| {_ms(stats.max)} |"
            )
    return rows


def per_case(runs: dict[str, list[list[Record]]]) -> list[str]:
    rows = [
        "| Case | Path | Tokens (mean) | Ours (mean) | LiteLLM (mean) | Wall p50 (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for case_id in sorted(runs):
        case_runs = runs[case_id]
        tokens = mean(sum(r["tokens_used"] for r in records) for records in case_runs)
        ours = mean(_cost(records, "cost_usd") for records in case_runs)
        theirs = mean(_cost(records, "litellm_cost_usd") for records in case_runs)
        wall = summarize([case_wall_ms(records) for records in case_runs]).p50
        rows.append(
            f"| {case_id} | {path_of(case_id)} | {tokens:,.0f} | {_usd(ours)} | {_usd(theirs)} "
            f"| {_s(wall)} |"
        )
    return rows


def retry_cost(runs: dict[str, list[list[Record]]]) -> list[str]:
    rows = [
        "| Case | Risk attempts | Risk step p50 (ms) | Tokens (mean) | Cost (mean) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for case_id in ("APP-0001", "APP-0008"):
        case_runs = runs[case_id]
        risk = [r for records in case_runs for r in records if r["step"] == "risk_assessment"]
        attempts = max(r["attempts_total"] for r in risk)
        risk_ms = summarize([r["duration_ms"] for r in risk]).p50
        tokens = mean(sum(r["tokens_used"] for r in records) for records in case_runs)
        cost = mean(_cost(records, "cost_usd") for records in case_runs)
        rows.append(f"| {case_id} | {attempts} | {_ms(risk_ms)} | {tokens:,.0f} | {_usd(cost)} |")
    return rows


def model_totals(runs: dict[str, list[list[Record]]]) -> list[str]:
    tokens_in: dict[str, int] = defaultdict(int)
    tokens_out: dict[str, int] = defaultdict(int)
    ours = theirs = 0.0
    for case_runs in runs.values():
        for records in case_runs:
            ours += _cost(records, "cost_usd")
            theirs += _cost(records, "litellm_cost_usd")
            for record in records:
                if record["model"]:
                    tokens_in[record["model"]] += record["tokens_in"]
                    tokens_out[record["model"]] += record["tokens_out"]
    rows = ["| Model | Input tokens | Output tokens |", "| --- | ---: | ---: |"]
    for model in sorted(tokens_in):
        rows.append(f"| {model} | {tokens_in[model]:,} | {tokens_out[model]:,} |")
    rows += [
        "",
        f"Total over all runs: ours {_usd(ours)}, LiteLLM {_usd(theirs)}, "
        f"difference {ours - theirs:+.6f}.",
    ]
    return rows


def critical_path(runs: dict[str, list[list[Record]]]) -> list[str]:
    """Mean share of each step in an approve case, where every step runs."""
    rows = ["| Step | Mean (ms) | Share of the case |", "| --- | ---: | ---: |"]
    approve = [records for c, rs in runs.items() if path_of(c) == "approve" for records in rs]
    walls = mean(case_wall_ms(records) for records in approve)
    for step in STEPS:
        durations = [r["duration_ms"] for records in approve for r in records if r["step"] == step]
        rows.append(f"| {step} | {_ms(mean(durations))} | {mean(durations) / walls:.0%} |")
    rows.append(f"| whole case (wall) | {_ms(walls)} | 100% |")
    return rows


def timeout_headroom(runs: dict[str, list[list[Record]]]) -> list[str]:
    """The successful LLM attempt's duration per step, against that step's call timeout."""
    rows = [
        "| Step | Calls | p50 (ms) | p95 (ms) | max (ms) | Timeout (ms) | max / timeout |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    by_step: dict[str, list[float]] = defaultdict(list)
    for case_runs in runs.values():
        for records in case_runs:
            for record in records:
                if record["step"] in TIMEOUT_S and record["model"]:
                    ok = [a for a in record["attempts"] if a["status"] == "ok"]
                    by_step[record["step"]] += [a["duration_ms"] for a in ok]
    for step, timeout in TIMEOUT_S.items():
        stats = summarize(by_step[step])
        rows.append(
            f"| {step} | {stats.n} | {_ms(stats.p50)} | {_ms(stats.p95)} | {_ms(stats.max)} "
            f"| {_ms(timeout * 1000)} | {stats.max / (timeout * 1000):.0%} |"
        )
    return rows


def main(argv: list[str]) -> None:
    folder = Path(argv[1]) if len(argv) > 1 else ROOT / "traces" / "part4"
    runs = load(folder)
    sections = {
        "End-to-end latency by path": end_to_end(runs),
        "Per-agent latency by path": per_agent(runs),
        "Tokens and cost per case": per_case(runs),
        "Retry cost: APP-0008 vs APP-0001": retry_cost(runs),
        "Tokens per model and total cost": model_totals(runs),
        "Critical path (approve cases)": critical_path(runs),
        "LLM call time against its timeout": timeout_headroom(runs),
    }
    total = sum(len(case_runs) for case_runs in runs.values())
    print(f"<!-- generated by scripts/cost_latency.py from {total} runs -->")
    for title, rows in sections.items():
        print(f"\n### {title}\n")
        print("\n".join(rows))


if __name__ == "__main__":
    main(sys.argv)
