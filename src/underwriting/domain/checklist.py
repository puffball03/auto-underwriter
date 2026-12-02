"""Reviewer checklist: built by code, one tested template per reason code.

The recommendation LLM may write a summary above the items; it cannot add or remove them.
"""

from collections.abc import Iterable
from itertools import product

from underwriting.domain.models import DomainModel, DrivingEvent, EventType
from underwriting.domain.reason_codes import Agent, FailureKind, ReasonCode


class ReviewerChecklist(DomainModel):
    items: list[str]
    completed_steps: list[str]
    missing_data: list[str]


_EVENT_LABELS = {
    EventType.AT_FAULT_ACCIDENT: "at-fault accident",
    EventType.RECKLESS_DRIVING: "reckless driving",
    EventType.SPEEDING_15_PLUS: "speeding 15+ mph over",
    EventType.SPEEDING_1_TO_14: "speeding 1 to 14 mph over",
    EventType.CARELESS_DRIVING: "careless driving",
    EventType.FAILURE_TO_YIELD: "failure to yield",
    EventType.IMPROPER_PASSING: "improper passing",
    EventType.NON_AT_FAULT_ACCIDENT: "non-at-fault accident",
    EventType.COMPREHENSIVE_CLAIM: "comprehensive claim",
    EventType.DUI: "DUI",
}

_TEMPLATES = {
    ReasonCode.MISSING_REQUIRED_FIELD: (
        "Required application fields are missing; obtain them from the applicant before deciding."
    ),
    ReasonCode.MVR_NOT_FOUND: (
        "No MVR was found for the license number; confirm the number with the applicant and "
        "re-run the MVR."
    ),
    ReasonCode.VIN_NOT_FOUND: (
        "The VIN could not be decoded; confirm the VIN against the registration."
    ),
    ReasonCode.CLAIMS_UNAVAILABLE: "Claims history could not be retrieved; pull it manually.",
    ReasonCode.INELIGIBLE_POINTS: (
        "The driver has 7 or more eligibility points; confirm the point events on the MVR."
    ),
    ReasonCode.DISQUALIFIER_DUI: "A DUI within 36 months was found; confirm it on the MVR.",
    ReasonCode.DISQUALIFIER_LICENSE_SUSPENDED: (
        "The license is suspended; confirm the license status with the NJ MVC."
    ),
    ReasonCode.DISQUALIFIER_LICENSE_REVOKED: (
        "The license is revoked; confirm the license status with the NJ MVC."
    ),
    ReasonCode.HOUSEHOLD_DRIVER_INELIGIBLE: (
        "A listed household driver is ineligible; review whether to exclude that driver."
    ),
    ReasonCode.BUDGET_EXCEEDED: (
        "The case ran out of its processing time budget; re-run it or finish the remaining steps."
    ),
    ReasonCode.LOW_CONFIDENCE: (
        "Confidence is below 0.70; review the missing and conflicting data listed below."
    ),
    ReasonCode.HIGH_VEHICLE_VALUE: (
        "The vehicle is valued over $80,000; verify the value and any required inspection."
    ),
    ReasonCode.NEAR_TIER_CUTOFF: (
        "The score is within 0.03 of a tier cutoff and the driver has 5 to 6 points; "
        "confirm the tier by hand."
    ),
}

_ESCALATIONS = {
    ReasonCode.escalated(agent, kind): (agent, kind) for agent, kind in product(Agent, FailureKind)
}


def build_checklist(
    *,
    reason_codes: Iterable[ReasonCode],
    discrepancies: Iterable[DrivingEvent],
    completed_steps: list[str],
    missing_data: list[str],
) -> ReviewerChecklist:
    events = list(discrepancies)
    items = [item for code in dict.fromkeys(reason_codes) for item in _items_for(code, events)]
    return ReviewerChecklist(
        items=items, completed_steps=completed_steps, missing_data=missing_data
    )


def _items_for(code: ReasonCode, discrepancies: list[DrivingEvent]) -> list[str]:
    if code is ReasonCode.MATERIAL_DISCREPANCY:
        # The policy only adds this code when discrepancies exist; one item per event.
        return [
            f"Verify undisclosed {_EVENT_LABELS[event.event_type]} on "
            f"{event.event_date.isoformat()} with the applicant."
            for event in discrepancies
        ]
    if code in _ESCALATIONS:
        agent, kind = _ESCALATIONS[code]
        return [
            f"The {_label(agent)} step failed after retries ({_label(kind)}); complete it manually."
        ]
    return [_TEMPLATES[code]]


def _label(value: Agent | FailureKind) -> str:
    return value.value.replace("_", " ")
