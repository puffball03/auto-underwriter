"""The eligibility gate: deterministic, and run before any reasoning LLM.

An eligible person can only be approved or referred, never denied (N.J.A.C. 11:3-34). There is
no "borderline" exception: 7 points or any hard disqualifier makes a driver ineligible.
"""

from collections.abc import Iterable, Sequence
from datetime import date

from underwriting.domain.models import (
    DriverEligibility,
    DriverHistory,
    EligibilityResult,
    EventType,
    GuardOutcome,
    LicenseStatus,
)
from underwriting.domain.points import PointsSchedule, points_for_driver, window_events
from underwriting.domain.reason_codes import ReasonCode

# N.J.A.C. 11:3-34: 7 or more insurance eligibility points in 3 years is not an eligible person.
INELIGIBLE_AT_POINTS = 7

PAIP_NOTE = (
    "Not an eligible person under N.J.A.C. 11:3-34, so voluntary coverage cannot be offered. "
    "Coverage is available through the New Jersey Personal Automobile Insurance Plan (NJ PAIP)."
)

_LICENSE_DISQUALIFIERS = {
    LicenseStatus.SUSPENDED: ReasonCode.DISQUALIFIER_LICENSE_SUSPENDED,
    LicenseStatus.REVOKED: ReasonCode.DISQUALIFIER_LICENSE_REVOKED,
}

_EVENT_DISQUALIFIERS = {
    EventType.DUI: ReasonCode.DISQUALIFIER_DUI,
}


def assess_eligibility(
    drivers: Sequence[DriverHistory],
    *,
    application_date: date,
    schedule: PointsSchedule,
) -> EligibilityResult:
    """Assess every listed driver; drivers[0] is the applicant."""
    if not drivers:
        raise ValueError("at least one driver is required")
    assessed = [_assess_driver(driver, application_date, schedule) for driver in drivers]
    applicant, others = assessed[0], assessed[1:]

    if not applicant.eligible:
        return EligibilityResult(
            drivers=assessed,
            guard_outcome=GuardOutcome.DENY,
            reason_codes=_unique(code for driver in assessed for code in _driver_codes(driver)),
            note=PAIP_NOTE,
        )
    if any(not driver.eligible for driver in others):
        return EligibilityResult(
            drivers=assessed,
            guard_outcome=GuardOutcome.REFER,
            reason_codes=[ReasonCode.HOUSEHOLD_DRIVER_INELIGIBLE],
        )
    return EligibilityResult(drivers=assessed, guard_outcome=GuardOutcome.ELIGIBLE)


def _assess_driver(
    driver: DriverHistory, application_date: date, schedule: PointsSchedule
) -> DriverEligibility:
    points = points_for_driver(
        records=driver.records,
        disclosures=driver.disclosures,
        application_date=application_date,
        schedule=schedule,
    )
    disqualifiers = _disqualifiers(driver, application_date, schedule)
    return DriverEligibility(
        license_number=driver.license_number,
        points=points,
        disqualifiers=disqualifiers,
        eligible=points < INELIGIBLE_AT_POINTS and not disqualifiers,
    )


def _disqualifiers(
    driver: DriverHistory, application_date: date, schedule: PointsSchedule
) -> list[ReasonCode]:
    events = window_events(
        records=driver.records,
        disclosures=driver.disclosures,
        application_date=application_date,
        lookback_months=schedule.lookback_months,
    )
    found_types = {event_type for _, event_type in events}
    codes = [code for event_type, code in _EVENT_DISQUALIFIERS.items() if event_type in found_types]
    if driver.license_status in _LICENSE_DISQUALIFIERS:
        codes.append(_LICENSE_DISQUALIFIERS[driver.license_status])
    return codes


def _driver_codes(driver: DriverEligibility) -> list[ReasonCode]:
    points_code = [ReasonCode.INELIGIBLE_POINTS] if driver.points >= INELIGIBLE_AT_POINTS else []
    return points_code + driver.disqualifiers


def _unique(codes: Iterable[ReasonCode]) -> list[ReasonCode]:
    # Keep first-seen order so the applicant's codes lead.
    return list(dict.fromkeys(codes))
