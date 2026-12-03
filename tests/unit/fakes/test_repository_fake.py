from datetime import UTC, datetime

from tests.fakes.repository import InMemoryCaseRepository
from underwriting.domain.models import CaseRecord, Outcome, Status
from underwriting.domain.reason_codes import ReasonCode
from underwriting.ports.repository import CaseRepository, DecisionAudit, Referral

NEW_CASE = CaseRecord(case_id="APP-0001")
COMPLETED_CASE = CaseRecord(case_id="APP-0001", status=Status.COMPLETED)
OTHER_CASE = CaseRecord(case_id="APP-0002")

REFERRAL = Referral(case_id="APP-0007", reason_codes=[ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT])
AUDIT = DecisionAudit(
    case_id="APP-0002",
    outcome=Outcome.DENY,
    reason_codes=[ReasonCode.DISQUALIFIER_DUI],
    decided_at=datetime(2026, 12, 2, 15, 30, tzinfo=UTC),
)


def test_in_memory_repository_satisfies_protocol():
    repository: CaseRepository = InMemoryCaseRepository()

    assert isinstance(repository, CaseRepository)


def test_in_memory_repository_save_stores_case_by_id():
    repository = InMemoryCaseRepository()

    repository.save(NEW_CASE)

    assert repository.cases["APP-0001"] == NEW_CASE


def test_in_memory_repository_save_twice_upserts_latest():
    repository = InMemoryCaseRepository()

    repository.save(NEW_CASE)
    repository.save(COMPLETED_CASE)

    assert repository.cases["APP-0001"].status is Status.COMPLETED


def test_in_memory_repository_save_twice_keeps_one_row():
    repository = InMemoryCaseRepository()

    repository.save(NEW_CASE)
    repository.save(COMPLETED_CASE)

    assert list(repository.cases) == ["APP-0001"]


def test_in_memory_repository_keeps_cases_apart():
    repository = InMemoryCaseRepository()

    repository.save(NEW_CASE)
    repository.save(OTHER_CASE)

    assert set(repository.cases) == {"APP-0001", "APP-0002"}


def test_in_memory_repository_records_every_save_in_order():
    # Lets graph tests assert that each node upserted the case once.
    repository = InMemoryCaseRepository()

    repository.save(NEW_CASE)
    repository.save(COMPLETED_CASE)

    assert repository.saves == [NEW_CASE, COMPLETED_CASE]


def test_in_memory_repository_enqueue_referral_appends():
    repository = InMemoryCaseRepository()

    repository.enqueue_referral(REFERRAL)

    assert repository.referrals == [REFERRAL]


def test_in_memory_repository_record_decision_appends():
    repository = InMemoryCaseRepository()

    repository.record_decision(AUDIT)

    assert repository.decisions == [AUDIT]


def test_in_memory_repository_starts_empty():
    assert InMemoryCaseRepository().cases == {}
