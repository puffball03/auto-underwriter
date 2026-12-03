from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from underwriting.domain.models import CaseRecord
from underwriting.ports.repository import CaseRepository, DecisionAudit, Referral

DECIDED_AT = datetime(2026, 12, 2, 15, 30, tzinfo=UTC)

AUDIT_FIELDS: dict[str, Any] = {
    "case_id": "APP-0001",
    "outcome": "approve",
    "tier": "preferred",
    "risk_score": 0.075,
    "reason_codes": [],
    "model": "azure_ai/claude-sonnet-4-5",
    "prompt_version": "recommendation_v1",
    "decided_at": DECIDED_AT,
}

REFERRAL_FIELDS: dict[str, Any] = {
    "case_id": "APP-0007",
    "reason_codes": ["ESCALATED_RISK_SCORING_TIMEOUT"],
    "checklist": ["Risk scoring timed out after 3 attempts; score the case manually."],
    "completed_steps": ["intake", "enrichment", "eligibility"],
    "missing_data": ["risk score", "tier"],
}


class _InMemoryRepository:
    """Smallest CaseRepository: pyright checks these signatures against the protocol in CI."""

    def __init__(self) -> None:
        self.cases: dict[str, CaseRecord] = {}

    def save(self, case: CaseRecord) -> None:
        self.cases[case.case_id] = case

    def enqueue_referral(self, referral: Referral) -> None:
        pass

    def record_decision(self, audit: DecisionAudit) -> None:
        pass

    def get_case(self, case_id: str) -> CaseRecord | None:
        return self.cases.get(case_id)

    def list_cases(self) -> list[CaseRecord]:
        return list(self.cases.values())

    def list_referrals(self) -> list[Referral]:
        return []

    def list_decisions(self) -> list[DecisionAudit]:
        return []


# ---------- Referral ----------
def test_referral_valid_fields_parse():
    assert Referral.model_validate(REFERRAL_FIELDS).case_id == "APP-0007"


def test_referral_without_reason_codes_is_rejected():
    # Every refer must say why, so the reviewer knows what to check.
    with pytest.raises(ValidationError):
        Referral.model_validate({**REFERRAL_FIELDS, "reason_codes": []})


# ---------- DecisionAudit ----------
def test_decision_audit_valid_fields_parse():
    assert DecisionAudit.model_validate(AUDIT_FIELDS).prompt_version == "recommendation_v1"


def test_decision_audit_naive_timestamp_is_rejected():
    # Audit timestamps must be unambiguous; a naive datetime has no time zone.
    with pytest.raises(ValidationError):
        DecisionAudit.model_validate({**AUDIT_FIELDS, "decided_at": datetime(2026, 12, 2, 15, 30)})


def test_decision_audit_deny_without_tier_is_accepted():
    audit = DecisionAudit.model_validate(
        {
            **AUDIT_FIELDS,
            "outcome": "deny",
            "tier": None,
            "risk_score": None,
            "reason_codes": ["DISQUALIFIER_DUI"],
        }
    )

    assert audit.tier is None


def test_decision_audit_model_may_be_none_for_code_only_decisions():
    # An escalation refer is written by code, so no model answered.
    audit = DecisionAudit.model_validate({**AUDIT_FIELDS, "model": None, "prompt_version": None})

    assert audit.model is None


# ---------- CaseRepository protocol ----------
def test_case_repository_fake_satisfies_protocol():
    repository: CaseRepository = _InMemoryRepository()

    assert isinstance(repository, CaseRepository)
