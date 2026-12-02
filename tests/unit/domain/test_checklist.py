from datetime import date

import pytest

from underwriting.domain.checklist import ReviewerChecklist, build_checklist
from underwriting.domain.models import DrivingEvent, EventType
from underwriting.domain.reason_codes import ReasonCode

SPEEDING = DrivingEvent(event_date=date(2025, 6, 14), event_type=EventType.SPEEDING_1_TO_14)
ACCIDENT = DrivingEvent(event_date=date(2024, 2, 3), event_type=EventType.AT_FAULT_ACCIDENT)

COMPLETED_STEPS = ["intake", "enrichment", "eligibility"]
MISSING_DATA = ["risk score", "tier"]

ALL_CODES = list(ReasonCode)


def _build(
    *codes: ReasonCode, discrepancies: tuple[DrivingEvent, ...] = (SPEEDING,)
) -> ReviewerChecklist:
    return build_checklist(
        reason_codes=list(codes),
        discrepancies=list(discrepancies),
        completed_steps=COMPLETED_STEPS,
        missing_data=MISSING_DATA,
    )


def _item(code: ReasonCode) -> str:
    return _build(code).items[0]


# ---------- one template per reason code ----------
@pytest.mark.parametrize("code", ALL_CODES, ids=[code.value for code in ALL_CODES])
def test_checklist_every_reason_code_has_one_item(code: ReasonCode):
    assert len(_build(code).items) == 1


def test_checklist_templates_are_distinct_per_code():
    # Guards against a copy-pasted template: every code must tell the reviewer something different.
    items = {_item(code) for code in ALL_CODES}

    assert len(items) == len(ALL_CODES)


# ---------- templates with case data ----------
def test_checklist_material_discrepancy_names_the_event_date():
    assert "2025-06-14" in _item(ReasonCode.MATERIAL_DISCREPANCY)


def test_checklist_material_discrepancy_names_the_event_type():
    assert "speeding" in _item(ReasonCode.MATERIAL_DISCREPANCY).lower()


def test_checklist_material_discrepancy_lists_one_item_per_event():
    checklist = _build(ReasonCode.MATERIAL_DISCREPANCY, discrepancies=(ACCIDENT, SPEEDING))

    assert len(checklist.items) == 2


def test_checklist_escalation_names_the_agent():
    assert "risk scoring" in _item(ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT).lower()


def test_checklist_escalation_names_the_failure():
    assert "timeout" in _item(ReasonCode.ESCALATED_RISK_SCORING_TIMEOUT).lower()


def test_checklist_claims_unavailable_asks_for_manual_pull():
    assert "manually" in _item(ReasonCode.CLAIMS_UNAVAILABLE).lower()


def test_checklist_mvr_not_found_mentions_the_mvr():
    assert "MVR" in _item(ReasonCode.MVR_NOT_FOUND)


# ---------- list behaviour ----------
def test_checklist_no_reason_codes_has_no_items():
    assert _build().items == []


def test_checklist_duplicate_code_yields_one_item():
    assert len(_build(ReasonCode.HIGH_VEHICLE_VALUE, ReasonCode.HIGH_VEHICLE_VALUE).items) == 1


def test_checklist_items_follow_reason_code_order():
    checklist = _build(ReasonCode.HIGH_VEHICLE_VALUE, ReasonCode.CLAIMS_UNAVAILABLE)

    assert checklist.items == [
        _item(ReasonCode.HIGH_VEHICLE_VALUE),
        _item(ReasonCode.CLAIMS_UNAVAILABLE),
    ]


# ---------- completed steps and missing data ----------
def test_checklist_keeps_completed_steps():
    assert _build(ReasonCode.LOW_CONFIDENCE).completed_steps == COMPLETED_STEPS


def test_checklist_keeps_missing_data():
    assert _build(ReasonCode.LOW_CONFIDENCE).missing_data == MISSING_DATA
