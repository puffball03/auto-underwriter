"""Insurance eligibility points per driver.

Events are the union of MVR records and self-disclosed events, deduplicated by date and event
type, so omitting an event can never lower a driver's points.
"""

import calendar
from collections.abc import Iterable
from datetime import date
from itertools import chain
from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from underwriting.domain.models import DrivingEvent, EventType


class PointsSchedule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    lookback_months: int = Field(gt=0)
    points: dict[EventType, Annotated[int, Field(ge=0)]]
    disqualifiers: frozenset[EventType] = frozenset()

    @model_validator(mode="after")
    def _every_event_type_listed_once(self) -> Self:
        both = self.points.keys() & self.disqualifiers
        if both:
            raise ValueError(f"listed under both points and disqualifiers: {_names(both)}")
        missing = set(EventType) - self.points.keys() - self.disqualifiers
        if missing:
            raise ValueError(f"event types missing from the schedule: {_names(missing)}")
        return self


def load_points_schedule(path: Path) -> PointsSchedule:
    return PointsSchedule.model_validate(yaml.safe_load(path.read_text()))


def window_events(
    *,
    records: Iterable[DrivingEvent],
    disclosures: Iterable[DrivingEvent],
    application_date: date,
    lookback_months: int,
) -> set[tuple[date, EventType]]:
    """The deduplicated union of both sources inside the lookback window, as (date, type) pairs."""
    return {
        (event.event_date, event.event_type)
        for event in chain(records, disclosures)
        if in_lookback(event.event_date, application_date, lookback_months)
    }


def in_lookback(event_date: date, application_date: date, lookback_months: int) -> bool:
    """True from the same day `lookback_months` before the application through the application."""
    return _months_before(application_date, lookback_months) <= event_date <= application_date


def points_for_driver(
    *,
    records: Iterable[DrivingEvent],
    disclosures: Iterable[DrivingEvent],
    application_date: date,
    schedule: PointsSchedule,
) -> int:
    events = window_events(
        records=records,
        disclosures=disclosures,
        application_date=application_date,
        lookback_months=schedule.lookback_months,
    )
    # Disqualifiers are absent from `points`; eligibility handles them, so they add nothing here.
    return sum(schedule.points.get(event_type, 0) for _, event_type in events)


def _months_before(day: date, months: int) -> date:
    # Same day of month, clamped to the target month's last day (2028-02-29 -> 2025-02-28).
    year, month_index = divmod(day.year * 12 + day.month - 1 - months, 12)
    month = month_index + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def _names(event_types: Iterable[EventType]) -> str:
    return ", ".join(sorted(event_type.value for event_type in event_types))
