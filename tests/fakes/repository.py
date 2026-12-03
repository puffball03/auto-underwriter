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
