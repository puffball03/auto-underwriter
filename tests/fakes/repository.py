"""In-memory case repository: the same upsert contract as SqliteCaseRepository, in a dict."""

from underwriting.domain.models import CaseRecord
from underwriting.ports.repository import DecisionAudit, Referral


class InMemoryCaseRepository:
    def __init__(self) -> None:
        self.cases: dict[str, CaseRecord] = {}  # one row per case id, like the cases table
        self.saves: list[CaseRecord] = []  # every save in order, for per-node assertions
        self.referrals: list[Referral] = []
        self.decisions: list[DecisionAudit] = []

    def save(self, case: CaseRecord) -> None:
        self.cases[case.case_id] = case
        self.saves.append(case)

    def enqueue_referral(self, referral: Referral) -> None:
        self.referrals.append(referral)

    def record_decision(self, audit: DecisionAudit) -> None:
        self.decisions.append(audit)

    def get_case(self, case_id: str) -> CaseRecord | None:
        return self.cases.get(case_id)

    def list_cases(self) -> list[CaseRecord]:
        return list(self.cases.values())  # dicts keep first-insertion order, like rowid

    def list_referrals(self) -> list[Referral]:
        return list(self.referrals)

    def list_decisions(self) -> list[DecisionAudit]:
        return list(self.decisions)
