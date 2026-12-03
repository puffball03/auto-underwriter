"""The shared state store: one ``cases`` row per case, plus the referral queue and decision audit.

Each case is stored whole as JSON (the record is the unit every node upserts), with ``status``
copied into its own column so operational queries need no JSON parsing. The queue and the audit
are append-only and keep their query-worthy fields (case id, outcome, tier) as real columns.
"""

import json
import sqlite3
import threading
from pathlib import Path
from types import TracebackType
from typing import Self

from underwriting.domain.models import CaseRecord
from underwriting.ports.repository import DecisionAudit, Referral

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id    TEXT PRIMARY KEY,
    status     TEXT NOT NULL,
    record     TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS referral_queue (
    id              INTEGER PRIMARY KEY,
    case_id         TEXT NOT NULL,
    reason_codes    TEXT NOT NULL,
    checklist       TEXT NOT NULL,
    completed_steps TEXT NOT NULL,
    missing_data    TEXT NOT NULL,
    enqueued_at     TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS decisions_audit (
    id             INTEGER PRIMARY KEY,
    case_id        TEXT NOT NULL,
    outcome        TEXT NOT NULL,
    tier           TEXT,
    risk_score     REAL,
    reason_codes   TEXT NOT NULL,
    model          TEXT,
    prompt_version TEXT,
    decided_at     TEXT NOT NULL
);
"""

_UPSERT_CASE = """
INSERT INTO cases (case_id, status, record) VALUES (?, ?, ?)
ON CONFLICT (case_id) DO UPDATE SET
    status = excluded.status, record = excluded.record, updated_at = CURRENT_TIMESTAMP
"""


class SqliteCaseRepository:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # One connection guarded by a lock: graph nodes may run on worker threads.
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._connection:
            self._connection.executescript(_SCHEMA)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._connection.close()

    def _write(self, sql: str, parameters: tuple[object, ...]) -> None:
        with self._lock, self._connection:  # the connection context commits or rolls back
            self._connection.execute(sql, parameters)

    def _read(self, sql: str, parameters: tuple[object, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._connection.execute(sql, parameters).fetchall()

    # ---------- writes ----------
    def save(self, case: CaseRecord) -> None:
        self._write(_UPSERT_CASE, (case.case_id, case.status.value, case.model_dump_json()))

    def enqueue_referral(self, referral: Referral) -> None:
        self._write(
            "INSERT INTO referral_queue (case_id, reason_codes, checklist, completed_steps,"
            " missing_data) VALUES (?, ?, ?, ?, ?)",
            (
                referral.case_id,
                json.dumps([code.value for code in referral.reason_codes]),
                json.dumps(referral.checklist),
                json.dumps(referral.completed_steps),
                json.dumps(referral.missing_data),
            ),
        )

    def record_decision(self, audit: DecisionAudit) -> None:
        self._write(
            "INSERT INTO decisions_audit (case_id, outcome, tier, risk_score, reason_codes, model,"
            " prompt_version, decided_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                audit.case_id,
                audit.outcome.value,
                None if audit.tier is None else audit.tier.value,
                audit.risk_score,
                json.dumps([code.value for code in audit.reason_codes]),
                audit.model,
                audit.prompt_version,
                audit.decided_at.isoformat(),  # keeps the UTC offset
            ),
        )

    # ---------- reads ----------
    def get_case(self, case_id: str) -> CaseRecord | None:
        rows = self._read("SELECT record FROM cases WHERE case_id = ?", (case_id,))
        return CaseRecord.model_validate_json(rows[0]["record"]) if rows else None

    def list_cases(self) -> list[CaseRecord]:
        rows = self._read("SELECT record FROM cases ORDER BY rowid")
        return [CaseRecord.model_validate_json(row["record"]) for row in rows]

    def list_referrals(self) -> list[Referral]:
        rows = self._read(
            "SELECT case_id, reason_codes, checklist, completed_steps, missing_data"
            " FROM referral_queue ORDER BY id"
        )
        return [Referral.model_validate(_decode(row, _REFERRAL_JSON)) for row in rows]

    def list_decisions(self) -> list[DecisionAudit]:
        rows = self._read(
            "SELECT case_id, outcome, tier, risk_score, reason_codes, model, prompt_version,"
            " decided_at FROM decisions_audit ORDER BY id"
        )
        return [DecisionAudit.model_validate(_decode(row, _AUDIT_JSON)) for row in rows]


# Columns stored as JSON text; everything else maps straight onto a model field.
_REFERRAL_JSON = frozenset({"reason_codes", "checklist", "completed_steps", "missing_data"})
_AUDIT_JSON = frozenset({"reason_codes"})


def _decode(row: sqlite3.Row, json_columns: frozenset[str]) -> dict[str, object]:
    return {
        column: json.loads(row[column]) if column in json_columns else row[column]
        for column in row.keys()  # noqa: SIM118 - sqlite3.Row has no __iter__ over names
    }
