"""Command line: run one application, or the full nine-case demo.

    uv run underwrite run fixtures/applications/APP-0001.json
    uv run underwrite demo

Live mode (Claude on Foundry through LiteLLM) is used when AZURE_AI_API_KEY and
AZURE_AI_API_BASE are set (``.env`` is loaded); otherwise the deterministic offline model runs,
so the demo and CI need no keys. ``--live`` / ``--offline`` force a mode.

Each case is saved to SQLite, its course-format trace written to ``<traces-dir>/<case>.jsonl``
and its summary table printed. The demo applies the catalog's fault injection (APP-0007 always
times out in risk scoring, APP-0008 once) unless FAULT_INJECTION is set, and exits 1 if any
outcome differs from ``expected_outcomes.yaml``.
"""

import argparse
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import yaml
from dotenv import load_dotenv

from underwriting.adapters.fault_injection import ENV_VAR as FAULT_ENV_VAR
from underwriting.adapters.fault_injection import FaultPlan, parse_faults
from underwriting.adapters.fixture_enrichment import FixtureEnrichmentService
from underwriting.adapters.litellm_client import (
    API_BASE_VAR,
    API_KEY_VAR,
    LiteLLMClient,
    build_router,
    load_routes,
)
from underwriting.adapters.offline_llm import OfflineLLMClient
from underwriting.adapters.sqlite_repository import SqliteCaseRepository
from underwriting.adapters.system_clock import SystemClock
from underwriting.agents.enrichment import EnrichmentPorts
from underwriting.domain.models import CaseRecord, RawApplication
from underwriting.domain.points import load_points_schedule
from underwriting.domain.scoring import load_tier_config
from underwriting.graph.build import run_case
from underwriting.graph.nodes import PipelineDeps
from underwriting.ports.llm import LLMClient
from underwriting.tracing.cost import load_pricing
from underwriting.tracing.exporter import CourseFormatSpanExporter
from underwriting.tracing.setup import TracingHandle, configure_tracing

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
FIXTURES = ROOT / "fixtures"
APPLICATIONS = FIXTURES / "applications"
EXPECTED_FILE = "expected_outcomes.yaml"


class _UsageError(Exception):
    pass


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="underwrite", description="Run one application, or the full nine-case demo."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run one application JSON file")
    run.add_argument("file", type=Path)
    demo = commands.add_parser("demo", help="run all nine mock applications")
    demo.add_argument("--applications", type=Path, default=APPLICATIONS)
    for command in (run, demo):
        mode = command.add_mutually_exclusive_group()
        mode.add_argument("--live", action="store_true", help="require Foundry (keys must be set)")
        mode.add_argument("--offline", action="store_true", help="use the offline model")
        command.add_argument("--traces-dir", type=Path, default=Path("traces"))
        command.add_argument("--db", type=Path, default=Path("data") / "cases.db")
    return parser


def _live(args: argparse.Namespace) -> bool:
    keys = {name: os.environ.get(name, "").strip() for name in (API_KEY_VAR, API_BASE_VAR)}
    if args.offline:
        return False
    if args.live:
        missing = [name for name, value in keys.items() if not value]
        if missing:
            raise _UsageError(f"--live needs {', '.join(missing)}; set it in .env")
        return True
    return all(keys.values())


def _llm(live: bool) -> LLMClient:
    if live:
        return LiteLLMClient(build_router(load_routes(CONFIG / "llm_routes.yaml")))
    return OfflineLLMClient()


def _no_wait(_seconds: float) -> None:
    """Offline runs skip simulated latency and backoff waits; live runs keep both."""


def _deps(live: bool, repository: SqliteCaseRepository, faults: str) -> PipelineDeps:
    sleeper: Callable[[float], None] = time.sleep if live else _no_wait
    fixtures = FixtureEnrichmentService.from_directory(FIXTURES, sleeper=sleeper)
    return PipelineDeps(
        llm=_llm(live),
        enrichment=EnrichmentPorts(mvr=fixtures.mvr, claims=fixtures.claims, vin=fixtures.vin),
        repository=repository,
        clock=SystemClock(),
        schedule=load_points_schedule(CONFIG / "nj_points.yaml"),
        tier_config=load_tier_config(CONFIG / "tier_weights.yaml"),
        sleeper=sleeper,
        fault_plan=FaultPlan(parse_faults(faults)),
    )


def _load(path: Path) -> RawApplication:
    if not path.is_file():
        raise _UsageError(f"no such application file: {path}")
    return RawApplication.model_validate_json(path.read_text())


def _outcome_line(case: CaseRecord) -> str:
    decision = case.decision
    if decision is None:
        return f"{case.case_id}: no decision ({case.status})"
    tier = f" ({decision.tier})" if decision.tier else ""
    codes = f" - {', '.join(decision.reason_codes)}" if decision.reason_codes else ""
    return f"{case.case_id}: {decision.outcome}{tier}{codes}"


def _run_one(
    raw: RawApplication,
    deps: PipelineDeps,
    tracing: TracingHandle,
    exporter: CourseFormatSpanExporter,
    traces_dir: Path,
) -> CaseRecord:
    case = run_case(raw, deps)
    tracing.flush()  # langsmith and the provider export on background threads
    exporter.write(case.case_id, traces_dir)
    print(exporter.summary_table(case.case_id))
    print(_outcome_line(case))
    print()
    return case


def _catalog_faults(applications: Path) -> str:
    expected = yaml.safe_load((applications / EXPECTED_FILE).read_text())
    return ",".join(row["fault"] for row in expected.values() if row.get("fault"))


def _demo(
    args: argparse.Namespace,
    deps: PipelineDeps,
    tracing: TracingHandle,
    exporter: CourseFormatSpanExporter,
) -> int:
    expected = yaml.safe_load((args.applications / EXPECTED_FILE).read_text())
    mismatches: list[str] = []
    for path in sorted(args.applications.glob("APP-*.json")):
        case = _run_one(_load(path), deps, tracing, exporter, args.traces_dir)
        want = expected.get(case.case_id, {}).get("outcome")
        got = case.decision.outcome.value if case.decision else None
        if want is not None and got != want:
            mismatches.append(f"{case.case_id}: expected {want}, got {got}")
    if mismatches:
        print("Outcomes that differ from the catalog:", *mismatches, sep="\n  ")
        return 1
    print(f"All {len(expected)} cases reached their catalog outcome.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    args = _parser().parse_args(argv)
    try:
        live = _live(args)
        raw = _load(args.file) if args.command == "run" else None
    except _UsageError as error:
        print(f"underwrite: {error}", file=sys.stderr)
        return 2

    faults = os.environ.get(FAULT_ENV_VAR, "")
    if args.command == "demo" and not faults:
        faults = _catalog_faults(args.applications)
    print(f"Mode: {'live (Foundry via LiteLLM)' if live else 'offline (deterministic model)'}")
    if faults:
        print(f"{FAULT_ENV_VAR}={faults}")
    print()

    exporter = CourseFormatSpanExporter(pricing=load_pricing(CONFIG / "pricing.yaml"))
    tracing = configure_tracing(exporter)
    try:
        with SqliteCaseRepository(args.db) as repository:
            deps = _deps(live, repository, faults)
            if raw is not None:
                _run_one(raw, deps, tracing, exporter, args.traces_dir)
                return 0
            return _demo(args, deps, tracing, exporter)
    finally:
        tracing.flush()


if __name__ == "__main__":
    sys.exit(main())
