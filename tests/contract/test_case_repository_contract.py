"""One contract, two repositories: the in-memory fake must behave exactly like SQLite."""

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from tests.fakes.repository import InMemoryCaseRepository
from underwriting.adapters.sqlite_repository import SqliteCaseRepository
from underwriting.domain.models import CaseRecord, Outcome, Source, Status, Tier
from underwriting.domain.reason_codes import ReasonCode
from underwriting.ports.repository import CaseRepository, DecisionAudit, Referral

NEW_CASE = CaseRecord(case_id="APP-0001")
OTHER_CASE = CaseRecord(case_id="APP-0002")

# A record with every slice filled in, so the round trip covers dates, enums, nested models,
# optional fields and frozensets (enrichment.unavailable), not just strings.
FULL_CASE = CaseRecord.model_validate(
    {
        "case_id": "APP-0004",
        "status": "completed",
        "applicant": {
            "drivers": [
                {
                    "full_name": "Tomas Ortega",
                    "date_of_birth": "1988-01-09",
                    "license_number": "O2618 90473 35521",
                    "year_first_licensed": 2014,
                    "disclosures": [],
                }
            ],
            "address": {
                "street": "210 Stelton Rd",
                "city": "Piscataway",
                "state": "NJ",
                "garaging_zip": "08854",
            },
            "vehicle": {
                "vin": "5YJ3E1EA7LF123456",
                "annual_mileage": 11500,
                "primary_use": "commute",
            },
        },
        "missing_fields": [],
        "enrichment": {
            "mvr": [
                {
                    "license_number": "O2618 90473 35521",
                    "license_status": "valid",
                    "events": [
                        {
                            "event_date": "2025-06-14",
                            "description": "39:4-98 SPEEDING 1-14 MPH OVER LIMIT",
                            "source": "mvr",
                        }
                    ],
                }
            ],
            "claims": [],
            "vehicle": {
                "vin": "5YJ3E1EA7LF123456",
                "make": "Tesla",
                "model": "Model 3",
                "year": 2020,
                "value_usd": 31000,
                "safety_rating": 5,
            },
            "unavailable": ["claims"],
        },
        "eligibility": {
            "drivers": [{"license_number": "O2618 90473 35521", "points": 2, "eligible": True}],
            "guard_outcome": "eligible",
        },
        "risk": {
            "base_score": 0.227,
            "adjustment": 0.01,
            "final_score": 0.237,
            "tier": "preferred",
            "factors": {"points": 0.114},
        },
        "decision": {
            "outcome": "refer",
            "reason_codes": ["MATERIAL_DISCREPANCY", "CLAIMS_UNAVAILABLE"],
            "rationale": "The MVR shows a speeding ticket the applicant did not disclose.",
            "reviewer_checklist": ["Verify undisclosed speeding on 2025-06-14 with applicant"],
        },
    }
)

REFERRAL = Referral(
    case_id="APP-0007",
    reason_codes=[ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT],
    checklist=["Risk scoring timed out after 3 attempts; score manually"],
    completed_steps=["intake", "enrichment", "eligibility"],
    missing_data=["risk"],
)
OTHER_REFERRAL = Referral(case_id="APP-0009", reason_codes=[ReasonCode.MISSING_REQUIRED_FIELD])

DECIDED_AT = datetime(2026, 12, 2, 15, 30, tzinfo=UTC)
AUDIT = DecisionAudit(
    case_id="APP-0001",
    outcome=Outcome.APPROVE,
    tier=Tier.PREFERRED,
    risk_score=0.105,
    reason_codes=[],
    model="azure_ai/claude-sonnet-4-5",
    prompt_version="recommendation_v1",
    decided_at=DECIDED_AT,
)
ESCALATION_AUDIT = DecisionAudit(
    case_id="APP-0007",
    outcome=Outcome.REFER,
    reason_codes=[ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT],
    decided_at=DECIDED_AT + timedelta(seconds=40),
)
EASTERN = timezone(timedelta(hours=-5))


def _stored(repository: CaseRepository, case_id: str) -> CaseRecord:
    case = repository.get_case(case_id)
    if case is None:
        raise AssertionError(f"{case_id} was not stored")
    return case


@pytest.fixture(params=["in_memory", "sqlite"])
def repository(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[CaseRepository]:
    if request.param == "in_memory":
        yield InMemoryCaseRepository()
        return
    sqlite = SqliteCaseRepository(tmp_path / "cases.db")
    yield sqlite
    sqlite.close()


# ---------- protocol ----------
def test_repository_satisfies_protocol(repository: CaseRepository):
    assert isinstance(repository, CaseRepository)


# ---------- cases ----------
def test_repository_unknown_case_is_none(repository: CaseRepository):
    assert repository.get_case("APP-0404") is None


def test_repository_save_then_get_round_trips_a_new_case(repository: CaseRepository):
    repository.save(NEW_CASE)

    assert repository.get_case("APP-0001") == NEW_CASE


def test_repository_save_then_get_round_trips_every_slice(repository: CaseRepository):
    repository.save(FULL_CASE)

    assert repository.get_case("APP-0004") == FULL_CASE


def test_repository_round_trip_keeps_frozensets(repository: CaseRepository):
    repository.save(FULL_CASE)

    enrichment = _stored(repository, "APP-0004").enrichment

    assert (enrichment.unavailable if enrichment else None) == frozenset({Source.CLAIMS})


def test_repository_save_twice_upserts_the_latest(repository: CaseRepository):
    repository.save(NEW_CASE)

    repository.save(NEW_CASE.model_copy(update={"status": Status.NEEDS_REVIEW}))

    assert repository.get_case("APP-0001") == NEW_CASE.model_copy(
        update={"status": Status.NEEDS_REVIEW}
    )


def test_repository_save_twice_keeps_one_row(repository: CaseRepository):
    repository.save(NEW_CASE)

    repository.save(NEW_CASE.model_copy(update={"status": Status.COMPLETED}))

    assert [case.case_id for case in repository.list_cases()] == ["APP-0001"]


def test_repository_keeps_cases_apart(repository: CaseRepository):
    repository.save(NEW_CASE)
    repository.save(OTHER_CASE)

    assert [case.case_id for case in repository.list_cases()] == ["APP-0001", "APP-0002"]


def test_repository_list_cases_starts_empty(repository: CaseRepository):
    assert repository.list_cases() == []


# ---------- referral queue ----------
def test_repository_enqueue_referral_round_trips(repository: CaseRepository):
    repository.enqueue_referral(REFERRAL)

    assert repository.list_referrals() == [REFERRAL]


def test_repository_referrals_keep_queue_order(repository: CaseRepository):
    repository.enqueue_referral(REFERRAL)
    repository.enqueue_referral(OTHER_REFERRAL)

    assert repository.list_referrals() == [REFERRAL, OTHER_REFERRAL]


def test_repository_referral_queue_starts_empty(repository: CaseRepository):
    assert repository.list_referrals() == []


# ---------- decisions audit ----------
def test_repository_record_decision_round_trips(repository: CaseRepository):
    repository.record_decision(AUDIT)

    assert repository.list_decisions() == [AUDIT]


def test_repository_audit_is_append_only(repository: CaseRepository):
    repository.record_decision(AUDIT)
    repository.record_decision(ESCALATION_AUDIT)

    assert repository.list_decisions() == [AUDIT, ESCALATION_AUDIT]


def test_repository_audit_keeps_the_decision_time_zone(repository: CaseRepository):
    eastern_audit = AUDIT.model_copy(update={"decided_at": DECIDED_AT.astimezone(EASTERN)})

    repository.record_decision(eastern_audit)

    assert repository.list_decisions()[0].decided_at.utcoffset() == timedelta(hours=-5)


def test_repository_audit_escalation_has_no_model(repository: CaseRepository):
    repository.record_decision(ESCALATION_AUDIT)

    assert repository.list_decisions()[0].model is None


def test_repository_decisions_audit_starts_empty(repository: CaseRepository):
    assert repository.list_decisions() == []
