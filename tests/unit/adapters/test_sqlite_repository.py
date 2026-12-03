"""SQLite-only behaviour; the shared contract lives in tests/contract."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from underwriting.adapters.sqlite_repository import SqliteCaseRepository
from underwriting.domain.models import CaseRecord, Outcome, Status
from underwriting.domain.reason_codes import ReasonCode
from underwriting.ports.repository import DecisionAudit, Referral

CASE = CaseRecord(case_id="APP-0001")
REFERRAL = Referral(case_id="APP-0009", reason_codes=[ReasonCode.MISSING_REQUIRED_FIELD])
AUDIT = DecisionAudit(
    case_id="APP-0002",
    outcome=Outcome.DENY,
    reason_codes=[ReasonCode.DISQUALIFIER_DUI],
    decided_at=datetime(2026, 12, 2, 15, 30, tzinfo=UTC),
)


def _rows(path: Path, sql: str) -> list[tuple[object, ...]]:
    with sqlite3.connect(path) as connection:
        return connection.execute(sql).fetchall()


def test_sqlite_repository_creates_the_three_tables(tmp_path: Path):
    path = tmp_path / "cases.db"

    SqliteCaseRepository(path).close()

    assert _rows(path, "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name") == [
        ("cases",),
        ("decisions_audit",),
        ("referral_queue",),
    ]


def test_sqlite_repository_case_survives_reopening(tmp_path: Path):
    path = tmp_path / "cases.db"
    with SqliteCaseRepository(path) as repository:
        repository.save(CASE)

    with SqliteCaseRepository(path) as reopened:
        assert reopened.get_case("APP-0001") == CASE


def test_sqlite_repository_referral_survives_reopening(tmp_path: Path):
    path = tmp_path / "cases.db"
    with SqliteCaseRepository(path) as repository:
        repository.enqueue_referral(REFERRAL)

    with SqliteCaseRepository(path) as reopened:
        assert reopened.list_referrals() == [REFERRAL]


def test_sqlite_repository_audit_survives_reopening(tmp_path: Path):
    path = tmp_path / "cases.db"
    with SqliteCaseRepository(path) as repository:
        repository.record_decision(AUDIT)

    with SqliteCaseRepository(path) as reopened:
        assert reopened.list_decisions() == [AUDIT]


def test_sqlite_repository_status_column_follows_the_upsert(tmp_path: Path):
    # status is its own column so the queue of cases needing review is one query away.
    path = tmp_path / "cases.db"
    with SqliteCaseRepository(path) as repository:
        repository.save(CASE)
        repository.save(CASE.model_copy(update={"status": Status.NEEDS_REVIEW}))

    assert _rows(path, "SELECT case_id, status FROM cases") == [("APP-0001", "needs_review")]


def test_sqlite_repository_audit_outcome_is_queryable(tmp_path: Path):
    path = tmp_path / "cases.db"
    with SqliteCaseRepository(path) as repository:
        repository.record_decision(AUDIT)

    assert _rows(path, "SELECT case_id, outcome FROM decisions_audit") == [("APP-0002", "deny")]


def test_sqlite_repository_referral_case_is_queryable(tmp_path: Path):
    path = tmp_path / "cases.db"
    with SqliteCaseRepository(path) as repository:
        repository.enqueue_referral(REFERRAL)

    assert _rows(path, "SELECT case_id FROM referral_queue") == [("APP-0009",)]


def test_sqlite_repository_creates_missing_parent_directory(tmp_path: Path):
    path = tmp_path / "data" / "cases.db"

    SqliteCaseRepository(path).close()

    assert path.exists()


def test_sqlite_repository_use_after_close_raises(tmp_path: Path):
    repository = SqliteCaseRepository(tmp_path / "cases.db")
    repository.close()

    with pytest.raises(sqlite3.ProgrammingError):
        repository.save(CASE)
