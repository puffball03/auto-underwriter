import copy
from datetime import date
from typing import Any

import pytest
from pydantic import ValidationError

from underwriting.domain.models import (
    Applicant,
    CaseRecord,
    Decision,
    DriverEligibility,
    EnrichmentResult,
    Outcome,
    RawApplication,
    RawDisclosure,
    Risk,
    Status,
    Tier,
    VehicleRecord,
)
from underwriting.domain.reason_codes import ReasonCode

Path = tuple[str | int, ...]

PRIMARY_DRIVER = {
    "full_name": "Dana Reyes",
    "date_of_birth": "1988-04-12",
    "license_number": "D1234 56789 01234",
    "year_first_licensed": 2014,
    "disclosures": [],
}

SECOND_DRIVER = {
    "full_name": "Sam Reyes",
    "date_of_birth": "1990-09-30",
    "license_number": "R9876 54321 09876",
    "year_first_licensed": 2012,
    "disclosures": [{"event_date": "2025-06-14", "description": "speeding 10 over on Route 1"}],
}

# Every required and optional intake field is present, so removing one field is the only change
# a test makes. test_applicant_valid_payload_parses guards that this payload is itself valid.
VALID_APPLICANT = {
    "drivers": [PRIMARY_DRIVER],
    "address": {"street": "12 Elm St", "city": "Princeton", "state": "NJ", "garaging_zip": "08540"},
    "vehicle": {
        "vin": "1HGCV1F30LA000001",
        "annual_mileage": 9000,
        "primary_use": "commute",
        "ownership": "owned",
        "anti_theft_devices": ["alarm"],
    },
    "phone": "609-555-0100",
    "email": "dana@example.com",
}

TWO_DRIVER_APPLICANT = {**VALID_APPLICANT, "drivers": [PRIMARY_DRIVER, SECOND_DRIVER]}

DRIVER_FIELDS = [
    "full_name",
    "date_of_birth",
    "license_number",
    "year_first_licensed",
    "disclosures",
]

REQUIRED_FIELDS: list[Path] = [
    ("drivers",),
    ("address",),
    ("vehicle",),
    *[("drivers", 0, field) for field in DRIVER_FIELDS],
    ("address", "street"),
    ("address", "city"),
    ("address", "state"),
    ("address", "garaging_zip"),
    ("vehicle", "vin"),
    ("vehicle", "annual_mileage"),
    ("vehicle", "primary_use"),
]

SECOND_DRIVER_REQUIRED_FIELDS: list[Path] = [("drivers", 1, field) for field in DRIVER_FIELDS]

# The intake LLM may return "" instead of null; a blank value must not pass as present.
BLANKABLE_FIELDS: list[Path] = [
    ("drivers", 0, "full_name"),
    ("drivers", 0, "license_number"),
    ("address", "street"),
    ("address", "city"),
    ("address", "garaging_zip"),
    ("vehicle", "vin"),
]

OPTIONAL_FIELDS: list[Path] = [
    ("phone",),
    ("email",),
    ("vehicle", "ownership"),
    ("vehicle", "anti_theft_devices"),
]

RISK = {
    "base_score": 0.20,
    "adjustment": 0.0,
    "final_score": 0.20,
    "tier": "preferred",
    "factors": {"points": 0.0, "experience": 0.0, "mileage": 0.075},
}

VEHICLE_RECORD = {
    "vin": "1HGCV1F30LA000001",
    "make": "Honda",
    "model": "Accord",
    "year": 2020,
    "value_usd": 24000,
    "safety_rating": 5,
}


def _path_id(path: Path) -> str:
    return "/".join(str(part) for part in path)


def _without(payload: dict[str, Any], path: Path) -> dict[str, Any]:
    result = copy.deepcopy(payload)
    parent: Any = result
    for part in path[:-1]:
        parent = parent[part]
    del parent[path[-1]]
    return result


def _with(payload: dict[str, Any], path: Path, value: Any) -> dict[str, Any]:
    result = copy.deepcopy(payload)
    parent: Any = result
    for part in path[:-1]:
        parent = parent[part]
    parent[path[-1]] = value
    return result


def _get(data: Any, path: Path) -> Any:
    for part in path:
        data = data[part]
    return data


def _decision(**overrides: Any) -> Decision:
    fields: dict[str, Any] = {
        "outcome": "approve",
        "tier": "preferred",
        "risk_score": 0.2,
        "reason_codes": [],
        "rationale": "Clean record.",
    }
    return Decision.model_validate({**fields, **overrides})


# ---------- applicant: fixture sanity ----------
def test_applicant_valid_payload_parses():
    assert Applicant.model_validate(VALID_APPLICANT).vehicle.vin == "1HGCV1F30LA000001"


def test_applicant_valid_two_driver_payload_parses():
    assert len(Applicant.model_validate(TWO_DRIVER_APPLICANT).drivers) == 2


# ---------- applicant: required fields ----------
@pytest.mark.parametrize("path", REQUIRED_FIELDS, ids=[_path_id(p) for p in REQUIRED_FIELDS])
def test_applicant_missing_required_field_is_rejected(path: Path):
    payload = _without(VALID_APPLICANT, path)

    with pytest.raises(ValidationError):
        Applicant.model_validate(payload)


@pytest.mark.parametrize(
    "path", SECOND_DRIVER_REQUIRED_FIELDS, ids=[_path_id(p) for p in SECOND_DRIVER_REQUIRED_FIELDS]
)
def test_applicant_listed_second_driver_missing_required_field_is_rejected(path: Path):
    payload = _without(TWO_DRIVER_APPLICANT, path)

    with pytest.raises(ValidationError):
        Applicant.model_validate(payload)


@pytest.mark.parametrize("path", BLANKABLE_FIELDS, ids=[_path_id(p) for p in BLANKABLE_FIELDS])
def test_applicant_blank_required_string_is_rejected(path: Path):
    payload = _with(VALID_APPLICANT, path, "")

    with pytest.raises(ValidationError):
        Applicant.model_validate(payload)


def test_applicant_empty_disclosure_list_is_accepted():
    payload = _with(VALID_APPLICANT, ("drivers", 0, "disclosures"), [])

    applicant = Applicant.model_validate(payload)

    assert applicant.drivers[0].disclosures == []


# ---------- applicant: driver count ----------
def test_applicant_no_drivers_is_rejected():
    payload = _with(VALID_APPLICANT, ("drivers",), [])

    with pytest.raises(ValidationError):
        Applicant.model_validate(payload)


def test_applicant_three_drivers_is_rejected():
    # Scope is up to 2 drivers per application.
    payload = _with(VALID_APPLICANT, ("drivers",), [PRIMARY_DRIVER, SECOND_DRIVER, SECOND_DRIVER])

    with pytest.raises(ValidationError):
        Applicant.model_validate(payload)


# ---------- applicant: optional fields ----------
@pytest.mark.parametrize("path", OPTIONAL_FIELDS, ids=[_path_id(p) for p in OPTIONAL_FIELDS])
def test_applicant_missing_optional_field_defaults_to_none(path: Path):
    payload = _without(VALID_APPLICANT, path)

    applicant = Applicant.model_validate(payload)

    assert _get(applicant.model_dump(), path) is None


# ---------- applicant: vehicle ----------
def test_applicant_negative_annual_mileage_is_rejected():
    payload = _with(VALID_APPLICANT, ("vehicle", "annual_mileage"), -1)

    with pytest.raises(ValidationError):
        Applicant.model_validate(payload)


def test_applicant_unknown_primary_use_is_rejected():
    payload = _with(VALID_APPLICANT, ("vehicle", "primary_use"), "racing")

    with pytest.raises(ValidationError):
        Applicant.model_validate(payload)


# ---------- enrichment ----------
def test_vehicle_record_safety_rating_above_five_is_rejected():
    with pytest.raises(ValidationError):
        VehicleRecord.model_validate({**VEHICLE_RECORD, "safety_rating": 6})


def test_vehicle_record_negative_value_is_rejected():
    with pytest.raises(ValidationError):
        VehicleRecord.model_validate({**VEHICLE_RECORD, "value_usd": -1})


def test_enrichment_result_defaults_to_no_unavailable_sources():
    assert EnrichmentResult().unavailable == set()


def test_enrichment_result_defaults_to_no_not_found_sources():
    assert EnrichmentResult().not_found == set()


# ---------- eligibility ----------
def test_driver_eligibility_negative_points_is_rejected():
    with pytest.raises(ValidationError):
        DriverEligibility(license_number="D1", points=-1, disqualifiers=[], eligible=True)


# ---------- risk ----------
def test_risk_adjustment_clamped_defaults_to_false():
    assert Risk.model_validate(RISK).adjustment_clamped is False


@pytest.mark.parametrize("adjustment", [-0.051, 0.051], ids=["below", "above"])
def test_risk_adjustment_beyond_five_hundredths_is_rejected(adjustment: float):
    with pytest.raises(ValidationError):
        Risk.model_validate({**RISK, "adjustment": adjustment})


@pytest.mark.parametrize("adjustment", [-0.05, 0.05], ids=["lower-edge", "upper-edge"])
def test_risk_adjustment_at_bound_is_accepted(adjustment: float):
    assert Risk.model_validate({**RISK, "adjustment": adjustment}).adjustment == pytest.approx(
        adjustment
    )


@pytest.mark.parametrize("score", [-0.01, 1.01], ids=["below-zero", "above-one"])
def test_risk_final_score_outside_unit_interval_is_rejected(score: float):
    with pytest.raises(ValidationError):
        Risk.model_validate({**RISK, "final_score": score})


# ---------- decision ----------
def test_decision_deny_without_tier_has_tier_none():
    decision = _decision(
        outcome="deny", tier=None, risk_score=None, reason_codes=["DISQUALIFIER_DUI"]
    )

    assert decision.tier is None


def test_decision_deny_without_risk_score_has_risk_score_none():
    decision = _decision(
        outcome="deny", tier=None, risk_score=None, reason_codes=["DISQUALIFIER_DUI"]
    )

    assert decision.risk_score is None


def test_decision_deny_with_tier_is_rejected():
    # Risk scoring never runs on a deny, so a tier on a deny means something skipped the guard.
    with pytest.raises(ValidationError):
        _decision(outcome="deny", tier="standard", risk_score=None)


def test_decision_deny_with_risk_score_is_rejected():
    with pytest.raises(ValidationError):
        _decision(outcome="deny", tier=None, risk_score=0.4)


def test_decision_approve_without_tier_is_rejected():
    with pytest.raises(ValidationError):
        _decision(outcome="approve", tier=None)


def test_decision_refer_without_tier_is_accepted():
    # An escalation before risk scoring refers with no tier.
    decision = _decision(
        outcome="refer",
        tier=None,
        risk_score=None,
        reason_codes=["ESCALATED_RISK_SCORING_TIMEOUT"],
    )

    assert decision.outcome is Outcome.REFER


def test_decision_reason_codes_parse_to_enum():
    decision = _decision(outcome="refer", reason_codes=["MATERIAL_DISCREPANCY"])

    assert decision.reason_codes == [ReasonCode.MATERIAL_DISCREPANCY]


def test_decision_tier_parses_to_enum():
    assert _decision(tier="nonstandard").tier is Tier.NONSTANDARD


# ---------- status ----------
def test_status_values_are_the_three_case_states():
    assert [status.value for status in Status] == ["in_progress", "needs_review", "completed"]


# ---------- case record ----------
def test_case_record_new_case_starts_in_progress():
    assert CaseRecord(case_id="APP-0001").status is Status.IN_PROGRESS


def test_case_record_new_case_has_no_decision():
    assert CaseRecord(case_id="APP-0001").decision is None


# ---------- raw application (intake input) ----------
RAW_APPLICATION = {
    "case_id": "APP-0001",
    "application_date": "2026-11-15",
    "drivers": [
        {
            "full_name": "Dana Whitfield",
            "date_of_birth": "03/14/1984",
            "license_number": "W3157 42086 19734",
            "first_licensed": "2016",
            "disclosures": [
                {"date": "06/14/2025", "description": "Speeding ticket, about 10 over"}
            ],
        }
    ],
    "street": "14 Alexander St",
    "city": "Princeton",
    "state": "NJ",
    "zip": "08540",
    "vin": "1HGCV1F34MA012345",
    "annual_mileage": "9,000 miles",
    "primary_use": "Commute to work",
}


def _raw(**changes: Any) -> RawApplication:
    return RawApplication.model_validate({**RAW_APPLICATION, **changes})


def test_raw_application_keeps_form_text_as_typed():
    assert _raw().annual_mileage == "9,000 miles"


def test_raw_application_parses_application_date():
    assert _raw().application_date == date(2026, 11, 15)


def test_raw_application_allows_a_missing_vin():
    # A missing required field is intake's to report, so the raw form must still parse.
    assert _raw(vin=None).vin is None


def test_raw_application_optional_fields_default_to_none():
    assert _raw().ownership is None


def test_raw_driver_disclosures_keep_the_applicants_words():
    assert _raw().drivers[0].disclosures == [
        RawDisclosure(date="06/14/2025", description="Speeding ticket, about 10 over")
    ]


def test_raw_application_needs_at_least_one_driver():
    with pytest.raises(ValidationError):
        _raw(drivers=[])


def test_raw_application_allows_at_most_two_drivers():
    driver = RAW_APPLICATION["drivers"][0]

    with pytest.raises(ValidationError):
        _raw(drivers=[driver, driver, driver])


def test_raw_application_blank_case_id_is_rejected():
    with pytest.raises(ValidationError):
        _raw(case_id=" ")


def test_raw_application_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        _raw(favourite_color="blue")
