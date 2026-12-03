"""CLI: ``underwrite run <file>`` and ``underwrite demo``, offline (no keys) by default.

Every test points the CLI at a temp traces folder and a temp SQLite file, and clears the Foundry
keys and FAULT_INJECTION from the environment unless the test sets them.
"""

import json
from pathlib import Path

import pytest

from tests.support.fixture_world import APPLICATIONS
from underwriting.adapters.sqlite_repository import SqliteCaseRepository
from underwriting.cli import main
from underwriting.domain.models import Outcome
from underwriting.domain.reason_codes import ReasonCode
from underwriting.tracing.cost import load_pricing

PRICING = load_pricing(Path(__file__).parents[2] / "config" / "pricing.yaml")


@pytest.fixture(autouse=True)
def _offline_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("AZURE_AI_API_KEY", "AZURE_AI_API_BASE", "FAULT_INJECTION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("underwriting.cli.load_dotenv", lambda *args, **kwargs: False)


def _args(tmp_path: Path, *command: str) -> list[str]:
    return [*command, "--traces-dir", str(tmp_path / "traces"), "--db", str(tmp_path / "cases.db")]


def _run(tmp_path: Path, case_id: str, *flags: str) -> int:
    return main(_args(tmp_path, "run", str(APPLICATIONS / f"{case_id}.json"), *flags))


def _outcome(tmp_path: Path, case_id: str) -> Outcome | None:
    with SqliteCaseRepository(tmp_path / "cases.db") as repository:
        case = repository.get_case(case_id)
    return case.decision.outcome if case and case.decision else None


def _codes(tmp_path: Path, case_id: str) -> list[ReasonCode]:
    with SqliteCaseRepository(tmp_path / "cases.db") as repository:
        case = repository.get_case(case_id)
    return case.decision.reason_codes if case and case.decision else []


# ---------- run ----------
def test_cli_run_succeeds(tmp_path: Path):
    assert _run(tmp_path, "APP-0001") == 0


def test_cli_run_prints_the_trace_summary_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    _run(tmp_path, "APP-0001")

    assert "risk_assessment" in capsys.readouterr().out


def test_cli_run_prices_the_summary_from_the_pricing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    _run(tmp_path, "APP-0001")

    assert f"pricing as of {PRICING.as_of.isoformat()}" in capsys.readouterr().out


def test_cli_run_prints_the_outcome(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    _run(tmp_path, "APP-0001")

    assert "APP-0001: approve (preferred)" in capsys.readouterr().out


def test_cli_run_writes_the_case_trace(tmp_path: Path):
    _run(tmp_path, "APP-0001")

    lines = (tmp_path / "traces" / "APP-0001.jsonl").read_text().splitlines()

    assert [json.loads(line)["step"] for line in lines] == [
        "intake",
        "enrichment",
        "eligibility",
        "risk_assessment",
        "recommendation",
    ]


def test_cli_run_saves_the_case_to_sqlite(tmp_path: Path):
    _run(tmp_path, "APP-0001")

    assert _outcome(tmp_path, "APP-0001") is Outcome.APPROVE


def test_cli_run_honours_fault_injection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FAULT_INJECTION", "risk_scoring:timeout:APP-0001:always")

    _run(tmp_path, "APP-0001")

    assert _codes(tmp_path, "APP-0001")[:1] == [ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT]


def test_cli_run_rejected_request_escalates_instead_of_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # A deployment name Foundry does not know (a 404) once escaped the graph as a traceback.
    monkeypatch.setenv("FAULT_INJECTION", "intake:request_rejected:APP-0001:always")

    assert _run(tmp_path, "APP-0001") == 0


def test_cli_run_rejected_request_is_recorded_as_an_escalation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("FAULT_INJECTION", "intake:request_rejected:APP-0001:always")

    _run(tmp_path, "APP-0001")

    assert [code.value for code in _codes(tmp_path, "APP-0001")[:1]] == [
        "ESCALATED_INTAKE_REQUEST_REJECTED"
    ]


def test_cli_run_missing_file_is_a_usage_error(tmp_path: Path):
    assert main(_args(tmp_path, "run", str(tmp_path / "nope.json"))) == 2


def test_cli_run_live_without_keys_is_a_usage_error(tmp_path: Path):
    assert _run(tmp_path, "APP-0001", "--live") == 2


def test_cli_run_live_without_keys_names_the_missing_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    _run(tmp_path, "APP-0001", "--live")

    assert "AZURE_AI_API_KEY" in capsys.readouterr().err


def test_cli_run_without_keys_runs_offline(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    _run(tmp_path, "APP-0001")

    assert "offline" in capsys.readouterr().out


# ---------- demo ----------
def test_cli_demo_succeeds_when_every_case_matches_the_catalog(tmp_path: Path):
    assert main(_args(tmp_path, "demo")) == 0


def test_cli_demo_writes_all_nine_traces(tmp_path: Path):
    main(_args(tmp_path, "demo"))

    assert sorted(path.stem for path in (tmp_path / "traces").glob("*.jsonl")) == [
        f"APP-{number:04d}" for number in range(1, 10)
    ]


def test_cli_demo_applies_the_catalog_faults(tmp_path: Path):
    main(_args(tmp_path, "demo"))

    assert _codes(tmp_path, "APP-0007")[:1] == [ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT]


def test_cli_demo_recovers_app_0008(tmp_path: Path):
    main(_args(tmp_path, "demo"))

    assert _outcome(tmp_path, "APP-0008") is Outcome.APPROVE


def test_cli_demo_prints_an_outcome_line_per_case(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    main(_args(tmp_path, "demo"))

    out = capsys.readouterr().out

    assert [f"APP-{number:04d}:" in out for number in range(1, 10)] == [True] * 9


def test_cli_demo_env_faults_replace_the_catalog_faults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # With FAULT_INJECTION set, APP-0007 runs clean and approves, so the demo reports a mismatch.
    monkeypatch.setenv("FAULT_INJECTION", "intake:timeout:APP-9999:always")

    assert main(_args(tmp_path, "demo")) == 1
