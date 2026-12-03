"""Data guards: the nine mock applications and their records really drive the catalog's paths.

The intake and enrichment LLMs are replaced here by plain lookups (``_CANONICAL`` maps every
fixture description to its event type), so the deterministic core can be run over each fixture.
If a fixture drifts, the path it was built for breaks here, long before an end-to-end test.
"""

import re
from datetime import date, datetime
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel, ConfigDict

from underwriting.adapters.fault_injection import parse_faults
from underwriting.adapters.fixture_enrichment import FixtureEnrichmentService
from underwriting.domain.decision_policy import HIGH_VEHICLE_VALUE_OVER, NEAR_CUTOFF_MARGIN
from underwriting.domain.discrepancy import find_discrepancies
from underwriting.domain.eligibility import assess_eligibility
from underwriting.domain.models import (
    ADJUSTMENT_BOUND,
    ClaimsHistory,
    DriverHistory,
    DrivingEvent,
    EligibilityResult,
    EventType,
    GuardOutcome,
    MVRRecord,
    Outcome,
    RawApplication,
    RawDriver,
    Tier,
    VehicleRecord,
)
from underwriting.domain.points import load_points_schedule
from underwriting.domain.reason_codes import ReasonCode
from underwriting.domain.scoring import (
    PREFERRED_BELOW,
    STANDARD_BELOW,
    RiskInputs,
    base_score,
    load_tier_config,
    tier_for,
)
from underwriting.ports.enrichment import NotFound

ROOT = Path(__file__).parents[3]
FIXTURES = ROOT / "fixtures"
APPLICATIONS = FIXTURES / "applications"
EXPECTED_FILE = APPLICATIONS / "expected_outcomes.yaml"
SCHEDULE = load_points_schedule(ROOT / "config" / "nj_points.yaml")
TIER_CONFIG = load_tier_config(ROOT / "config" / "tier_weights.yaml")
CASE_IDS = [f"APP-{number:04d}" for number in range(1, 10)]

# Stand-in for the enrichment LLM: every description used anywhere in the fixtures.
_CANONICAL: dict[str, EventType] = {
    # MVR entries (statute style)
    "39:4-98 SPEEDING 1-14 MPH OVER LIMIT": EventType.SPEEDING_1_TO_14,
    "39:4-98 SPEEDING 15-29 MPH OVER LIMIT": EventType.SPEEDING_15_PLUS,
    "39:4-50 DRIVING WHILE INTOXICATED": EventType.DUI,
    "39:4-97 CARELESS DRIVING": EventType.CARELESS_DRIVING,
    "ACCIDENT - DRIVER AT FAULT": EventType.AT_FAULT_ACCIDENT,
    # claims entries
    "Rear-ended another vehicle at a light": EventType.AT_FAULT_ACCIDENT,
    # applicant disclosures (their own words)
    "Speeding ticket, about 10 over": EventType.SPEEDING_1_TO_14,
    "Speeding ticket on the Parkway, 20 over": EventType.SPEEDING_15_PLUS,
    "DUI arrest": EventType.DUI,
    "Rear-ended someone at a red light, my fault": EventType.AT_FAULT_ACCIDENT,
    "Careless driving ticket": EventType.CARELESS_DRIVING,
}

SERVICE = FixtureEnrichmentService.from_directory(FIXTURES, sleeper=lambda _seconds: None)


# ---------- helpers ----------
def _app(case_id: str) -> RawApplication:
    return RawApplication.model_validate_json((APPLICATIONS / f"{case_id}.json").read_text())


class _Expectation(BaseModel):
    """One row of expected_outcomes.yaml, reused by the end-to-end tests."""

    model_config = ConfigDict(extra="forbid")

    outcome: Outcome
    tier: Tier | None
    reason_codes: list[ReasonCode]
    fault: str | None  # FAULT_INJECTION spec the case runs with, if any


def _expected() -> dict[str, dict[str, object]]:
    return yaml.safe_load(EXPECTED_FILE.read_text())


def _expectation(case_id: str) -> _Expectation:
    return _Expectation.model_validate(_expected()[case_id])


def _mvr(license_number: str) -> MVRRecord:
    record = SERVICE.mvr.lookup(license_number)
    assert not isinstance(record, NotFound), f"no MVR fixture for {license_number}"
    return record


def _vehicle(vin: str) -> VehicleRecord:
    record = SERVICE.vin.lookup(vin)
    assert not isinstance(record, NotFound), f"no VIN fixture for {vin}"
    return record


def _license(driver: RawDriver) -> str:
    assert driver.license_number is not None
    return driver.license_number


def _records(driver: RawDriver) -> list[DrivingEvent]:
    license_number = _license(driver)
    claims = SERVICE.claims.lookup(license_number)
    assert not isinstance(claims, NotFound), f"no claims fixture for {license_number}"
    mvr_events = [
        DrivingEvent(event_date=event.event_date, event_type=_CANONICAL[event.description])
        for event in _mvr(license_number).events
    ]
    claim_events = [
        DrivingEvent(event_date=claim.claim_date, event_type=_CANONICAL[claim.description])
        for claim in claims.claims
    ]
    return mvr_events + claim_events


def _disclosures(driver: RawDriver) -> list[DrivingEvent]:
    return [
        DrivingEvent(
            event_date=datetime.strptime(disclosure.date, "%m/%d/%Y").date(),
            event_type=_CANONICAL[disclosure.description],
        )
        for disclosure in driver.disclosures or []
    ]


def _history(driver: RawDriver) -> DriverHistory:
    return DriverHistory(
        license_number=_license(driver),
        license_status=_mvr(_license(driver)).license_status,
        records=_records(driver),
        disclosures=_disclosures(driver),
    )


def _eligibility(case_id: str) -> EligibilityResult:
    app = _app(case_id)
    return assess_eligibility(
        [_history(driver) for driver in app.drivers],
        application_date=app.application_date,
        schedule=SCHEDULE,
    )


def _discrepancies(case_id: str) -> list[DrivingEvent]:
    app = _app(case_id)
    applicant = app.drivers[0]
    return find_discrepancies(
        records=_records(applicant),
        disclosures=_disclosures(applicant),
        application_date=app.application_date,
        lookback_months=SCHEDULE.lookback_months,
    )


def _digits(raw: str | None) -> int:
    assert raw is not None
    return int(re.sub(r"\D", "", raw))


def _base_score(case_id: str) -> float:
    app = _app(case_id)
    assert app.vin is not None
    assert app.zip is not None
    vehicle = _vehicle(app.vin)
    inputs = RiskInputs(
        points=_eligibility(case_id).drivers[0].points,
        years_licensed=app.application_date.year - _digits(app.drivers[0].first_licensed),
        annual_mileage=_digits(app.annual_mileage),
        vehicle_value_usd=vehicle.value_usd,
        safety_rating=vehicle.safety_rating,
        non_at_fault_claims=0,
        garaging_zip=app.zip,
    )
    return base_score(inputs, TIER_CONFIG).total


def _all_descriptions() -> list[str]:
    mvr = [
        event.description
        for path in sorted((FIXTURES / "mvr").glob("*.json"))
        for event in MVRRecord.model_validate_json(path.read_text()).events
    ]
    claims = [
        claim.description
        for path in sorted((FIXTURES / "claims").glob("*.json"))
        for claim in ClaimsHistory.model_validate_json(path.read_text()).claims
    ]
    disclosures = [
        disclosure.description
        for case_id in CASE_IDS
        for driver in _app(case_id).drivers
        for disclosure in driver.disclosures or []
    ]
    return mvr + claims + disclosures


def _path(case_id: str) -> tuple[object, ...]:
    expected = _expectation(case_id)
    return (expected.outcome, expected.tier, tuple(expected.reason_codes), expected.fault)


def _same_applicant(left: str, right: str) -> bool:
    return _app(left).model_copy(update={"case_id": "X"}) == _app(right).model_copy(
        update={"case_id": "X"}
    )


ALL_LICENSES = [
    pytest.param(_license(driver), id=f"{case_id}-driver{index}")
    for case_id in CASE_IDS
    for index, driver in enumerate(_app(case_id).drivers, start=1)
]
ALL_VINS = [
    pytest.param(app.vin, id=case_id)
    for case_id in CASE_IDS
    for app in [_app(case_id)]
    if app.vin is not None
]


# ---------- catalog shape ----------
def test_catalog_has_exactly_the_nine_applications():
    assert sorted(path.stem for path in APPLICATIONS.glob("APP-*.json")) == CASE_IDS


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_application_parses_as_raw_application(case_id: str):
    assert isinstance(_app(case_id), RawApplication)


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_application_file_name_matches_case_id(case_id: str):
    assert _app(case_id).case_id == case_id


def test_expected_outcomes_cover_every_application():
    assert sorted(_expected()) == CASE_IDS


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_expected_outcome_uses_known_values(case_id: str):
    assert isinstance(_expectation(case_id), _Expectation)


def test_each_application_covers_a_distinct_path():
    assert len({_path(case_id) for case_id in CASE_IDS}) == len(CASE_IDS)


@pytest.mark.parametrize("case_id", ["APP-0007", "APP-0008"])
def test_fault_spec_parses_and_targets_its_own_case(case_id: str):
    assert [fault.case_id for fault in parse_faults(_expectation(case_id).fault or "")] == [case_id]


# ---------- records exist ----------
@pytest.mark.parametrize("license_number", ALL_LICENSES)
def test_every_driver_has_an_mvr_record(license_number: str):
    assert not isinstance(SERVICE.mvr.lookup(license_number), NotFound)


@pytest.mark.parametrize("license_number", ALL_LICENSES)
def test_every_driver_has_a_claims_history(license_number: str):
    assert not isinstance(SERVICE.claims.lookup(license_number), NotFound)


@pytest.mark.parametrize("vin", ALL_VINS)
def test_every_vin_has_a_vehicle_record(vin: str):
    assert not isinstance(SERVICE.vin.lookup(vin), NotFound)


def test_every_fixture_description_has_a_canonical_event_type():
    # Guards _CANONICAL itself: a new description must be mapped before a guard can use it.
    assert set(_all_descriptions()) <= _CANONICAL.keys()


# ---------- each application drives its path ----------
def test_app_0001_clean_applicant_has_no_points():
    assert _eligibility("APP-0001").drivers[0].points == 0


def test_app_0001_stays_preferred_after_the_largest_adjustment():
    assert tier_for(_base_score("APP-0001") + ADJUSTMENT_BOUND) is Tier.PREFERRED


def test_app_0001_is_not_near_a_tier_cutoff():
    assert PREFERRED_BELOW - _base_score("APP-0001") > NEAR_CUTOFF_MARGIN


def test_app_0001_has_no_discrepancy():
    assert _discrepancies("APP-0001") == []


def test_app_0002_dui_disqualifies():
    assert _eligibility("APP-0002").reason_codes == [ReasonCode.DISQUALIFIER_DUI]


def test_app_0002_dui_happened_18_months_before_application():
    app = _app("APP-0002")

    assert [event.event_date for event in _mvr(_license(app.drivers[0])).events] == [
        date(2025, 5, 16)
    ]


def test_app_0002_guard_denies():
    assert _eligibility("APP-0002").guard_outcome is GuardOutcome.DENY


def test_app_0003_has_exactly_seven_points():
    assert _eligibility("APP-0003").drivers[0].points == 7


def test_app_0003_guard_denies_on_points():
    assert _eligibility("APP-0003").reason_codes == [ReasonCode.INELIGIBLE_POINTS]


def test_app_0004_mvr_shows_an_undisclosed_speeding_ticket():
    assert _discrepancies("APP-0004") == [
        DrivingEvent(event_date=date(2025, 6, 14), event_type=EventType.SPEEDING_1_TO_14)
    ]


def test_app_0004_applicant_stays_eligible():
    assert _eligibility("APP-0004").guard_outcome is GuardOutcome.ELIGIBLE


def test_app_0005_has_two_drivers():
    assert len(_app("APP-0005").drivers) == 2


def test_app_0005_second_driver_is_ineligible():
    assert _eligibility("APP-0005").drivers[1].points >= 7


def test_app_0005_guard_refers_for_the_household_driver():
    assert _eligibility("APP-0005").reason_codes == [ReasonCode.HOUSEHOLD_DRIVER_INELIGIBLE]


def test_app_0005_applicant_has_no_discrepancy():
    assert _discrepancies("APP-0005") == []


def test_app_0006_has_four_points():
    assert _eligibility("APP-0006").drivers[0].points == 4


def test_app_0006_sports_car_is_under_the_high_value_trigger():
    app = _app("APP-0006")
    assert app.vin is not None

    assert _vehicle(app.vin).value_usd <= HIGH_VEHICLE_VALUE_OVER


def test_app_0006_stays_nonstandard_after_the_largest_adjustment():
    assert tier_for(_base_score("APP-0006") - ADJUSTMENT_BOUND) is Tier.NONSTANDARD


def test_app_0006_is_not_near_a_tier_cutoff():
    assert _base_score("APP-0006") - STANDARD_BELOW > NEAR_CUTOFF_MARGIN


def test_app_0006_has_no_discrepancy():
    assert _discrepancies("APP-0006") == []


@pytest.mark.parametrize("case_id", ["APP-0007", "APP-0008"])
def test_fault_cases_reuse_the_app_0001_applicant(case_id: str):
    assert _same_applicant(case_id, "APP-0001")


def test_app_0009_is_missing_its_vin():
    assert _app("APP-0009").vin is None
