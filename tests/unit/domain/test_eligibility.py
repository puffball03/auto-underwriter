from datetime import date
from pathlib import Path

import pytest

from underwriting.domain.eligibility import assess_eligibility
from underwriting.domain.models import (
    DriverHistory,
    DrivingEvent,
    EligibilityResult,
    EventType,
    GuardOutcome,
    LicenseStatus,
)
from underwriting.domain.points import load_points_schedule
from underwriting.domain.reason_codes import ReasonCode

SCHEDULE = load_points_schedule(Path(__file__).parents[3] / "config" / "nj_points.yaml")

APPLICATION_DATE = date(2026, 12, 1)
# 36 months before APPLICATION_DATE; the window includes this day.
WINDOW_START = date(2023, 12, 1)

# Three minor speeding tickets on different dates: 2 + 2 + 2.
SIX_POINTS = (
    DrivingEvent(event_date=date(2024, 3, 1), event_type=EventType.SPEEDING_1_TO_14),
    DrivingEvent(event_date=date(2025, 3, 1), event_type=EventType.SPEEDING_1_TO_14),
    DrivingEvent(event_date=date(2026, 3, 1), event_type=EventType.SPEEDING_1_TO_14),
)

# At-fault accident plus minor speeding: 5 + 2 (APP-0003).
SEVEN_POINTS = (
    DrivingEvent(event_date=date(2025, 5, 1), event_type=EventType.AT_FAULT_ACCIDENT),
    DrivingEvent(event_date=date(2026, 2, 1), event_type=EventType.SPEEDING_1_TO_14),
)

DUI_LAST_YEAR = DrivingEvent(event_date=date(2025, 12, 1), event_type=EventType.DUI)

PAIP_NOTE_TEXT = "New Jersey Personal Automobile Insurance Plan"


def _driver(
    *,
    records: tuple[DrivingEvent, ...] = (),
    disclosures: tuple[DrivingEvent, ...] = (),
    license_status: LicenseStatus = LicenseStatus.VALID,
    license_number: str = "P0001",
) -> DriverHistory:
    return DriverHistory(
        license_number=license_number,
        license_status=license_status,
        records=list(records),
        disclosures=list(disclosures),
    )


CLEAN_PRIMARY = _driver(license_number="P0001")
CLEAN_SECOND = _driver(license_number="S0002")
INELIGIBLE_SECOND = _driver(records=SEVEN_POINTS, license_number="S0002")

# Each hard disqualifier on an otherwise clean driver (0 points), with the code it must produce.
DISQUALIFIED_DRIVERS = [
    (_driver(records=(DUI_LAST_YEAR,)), ReasonCode.DISQUALIFIER_DUI),
    (_driver(license_status=LicenseStatus.SUSPENDED), ReasonCode.DISQUALIFIER_LICENSE_SUSPENDED),
    (_driver(license_status=LicenseStatus.REVOKED), ReasonCode.DISQUALIFIER_LICENSE_REVOKED),
]
DISQUALIFIER_IDS = ["dui", "suspended", "revoked"]


def _assess(*drivers: DriverHistory) -> EligibilityResult:
    return assess_eligibility(list(drivers), application_date=APPLICATION_DATE, schedule=SCHEDULE)


# ---------- points threshold ----------
def test_eligibility_records_driver_points():
    assert _assess(_driver(records=SIX_POINTS)).drivers[0].points == 6


def test_eligibility_six_points_driver_is_eligible():
    assert _assess(_driver(records=SIX_POINTS)).drivers[0].eligible is True


def test_eligibility_six_points_guard_is_eligible():
    assert _assess(_driver(records=SIX_POINTS)).guard_outcome is GuardOutcome.ELIGIBLE


def test_eligibility_seven_points_driver_is_ineligible():
    assert _assess(_driver(records=SEVEN_POINTS)).drivers[0].eligible is False


def test_eligibility_seven_points_guard_is_deny():
    # No "borderline" exception: 7 points is a deny, never a refer.
    assert _assess(_driver(records=SEVEN_POINTS)).guard_outcome is GuardOutcome.DENY


def test_eligibility_seven_points_reason_is_ineligible_points():
    assert _assess(_driver(records=SEVEN_POINTS)).reason_codes == [ReasonCode.INELIGIBLE_POINTS]


def test_eligibility_clean_driver_has_no_reason_codes():
    assert _assess(CLEAN_PRIMARY).reason_codes == []


# ---------- hard disqualifiers ----------
@pytest.mark.parametrize(("driver", "code"), DISQUALIFIED_DRIVERS, ids=DISQUALIFIER_IDS)
def test_eligibility_disqualifier_makes_driver_ineligible(driver: DriverHistory, code: ReasonCode):
    assert _assess(driver).drivers[0].eligible is False


@pytest.mark.parametrize(("driver", "code"), DISQUALIFIED_DRIVERS, ids=DISQUALIFIER_IDS)
def test_eligibility_disqualifier_guard_is_deny(driver: DriverHistory, code: ReasonCode):
    assert _assess(driver).guard_outcome is GuardOutcome.DENY


@pytest.mark.parametrize(("driver", "code"), DISQUALIFIED_DRIVERS, ids=DISQUALIFIER_IDS)
def test_eligibility_disqualifier_sets_its_reason_code(driver: DriverHistory, code: ReasonCode):
    assert _assess(driver).reason_codes == [code]


@pytest.mark.parametrize(("driver", "code"), DISQUALIFIED_DRIVERS, ids=DISQUALIFIER_IDS)
def test_eligibility_disqualifier_is_listed_on_the_driver(driver: DriverHistory, code: ReasonCode):
    assert _assess(driver).drivers[0].disqualifiers == [code]


def test_eligibility_disclosed_dui_missing_from_mvr_disqualifies():
    driver = _driver(records=(), disclosures=(DUI_LAST_YEAR,))

    result = _assess(driver)

    assert result.guard_outcome is GuardOutcome.DENY


def test_eligibility_dui_day_before_window_start_does_not_disqualify():
    old_dui = DrivingEvent(event_date=date(2023, 11, 30), event_type=EventType.DUI)

    result = _assess(_driver(records=(old_dui,)))

    assert result.guard_outcome is GuardOutcome.ELIGIBLE


def test_eligibility_dui_on_window_start_disqualifies():
    dui = DrivingEvent(event_date=WINDOW_START, event_type=EventType.DUI)

    result = _assess(_driver(records=(dui,)))

    assert result.guard_outcome is GuardOutcome.DENY


def test_eligibility_dui_with_seven_points_keeps_both_codes():
    driver = _driver(records=(*SEVEN_POINTS, DUI_LAST_YEAR))

    result = _assess(driver)

    assert set(result.reason_codes) == {
        ReasonCode.INELIGIBLE_POINTS,
        ReasonCode.DISQUALIFIER_DUI,
    }


# ---------- NJ PAIP note ----------
def test_eligibility_deny_note_points_to_nj_paip():
    note = _assess(_driver(records=SEVEN_POINTS)).note

    assert PAIP_NOTE_TEXT in (note or "")


def test_eligibility_eligible_has_no_note():
    assert _assess(CLEAN_PRIMARY).note is None


# ---------- household rule ----------
def test_eligibility_two_eligible_drivers_guard_is_eligible():
    assert _assess(CLEAN_PRIMARY, CLEAN_SECOND).guard_outcome is GuardOutcome.ELIGIBLE


def test_eligibility_eligible_primary_ineligible_second_guard_is_refer():
    assert _assess(CLEAN_PRIMARY, INELIGIBLE_SECOND).guard_outcome is GuardOutcome.REFER


def test_eligibility_eligible_primary_ineligible_second_reason_is_household():
    result = _assess(CLEAN_PRIMARY, INELIGIBLE_SECOND)

    assert result.reason_codes == [ReasonCode.HOUSEHOLD_DRIVER_INELIGIBLE]


def test_eligibility_household_refer_has_no_paip_note():
    # The applicant is eligible, so they are not sent to the residual market.
    assert _assess(CLEAN_PRIMARY, INELIGIBLE_SECOND).note is None


def test_eligibility_household_refer_flags_second_driver_ineligible():
    assert _assess(CLEAN_PRIMARY, INELIGIBLE_SECOND).drivers[1].eligible is False


def test_eligibility_household_refer_keeps_primary_eligible():
    assert _assess(CLEAN_PRIMARY, INELIGIBLE_SECOND).drivers[0].eligible is True


def test_eligibility_both_drivers_ineligible_guard_is_deny():
    primary = _driver(records=SEVEN_POINTS, license_number="P0001")

    result = _assess(primary, INELIGIBLE_SECOND)

    assert result.guard_outcome is GuardOutcome.DENY


def test_eligibility_both_drivers_ineligible_omits_household_code():
    primary = _driver(records=(DUI_LAST_YEAR,), license_number="P0001")

    result = _assess(primary, INELIGIBLE_SECOND)

    assert set(result.reason_codes) == {
        ReasonCode.DISQUALIFIER_DUI,
        ReasonCode.INELIGIBLE_POINTS,
    }


def test_eligibility_ineligible_primary_eligible_second_guard_is_deny():
    # The primary driver is the applicant; an eligible second driver cannot rescue them.
    primary = _driver(records=SEVEN_POINTS, license_number="P0001")

    result = _assess(primary, CLEAN_SECOND)

    assert result.guard_outcome is GuardOutcome.DENY


def test_eligibility_keeps_driver_order():
    result = _assess(CLEAN_PRIMARY, CLEAN_SECOND)

    assert [driver.license_number for driver in result.drivers] == ["P0001", "S0002"]


# ---------- input edges ----------
def test_eligibility_no_drivers_raises():
    with pytest.raises(ValueError, match="driver"):
        _assess()
