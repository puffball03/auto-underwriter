"""Discrepancy detection: a deterministic set difference, never an LLM judgment.

A discrepancy is an MVR or claims event inside the lookback window with no disclosure of the
same date and event type. The LLM only maps free text onto event types before this comparison.
"""

from collections.abc import Iterable
from datetime import date

from underwriting.domain.models import DrivingEvent
from underwriting.domain.points import in_lookback


def find_discrepancies(
    *,
    records: Iterable[DrivingEvent],
    disclosures: Iterable[DrivingEvent],
    application_date: date,
    lookback_months: int,
) -> list[DrivingEvent]:
    """Recorded events the applicant did not disclose, oldest first, each listed once."""
    disclosed = {(event.event_date, event.event_type) for event in disclosures}
    # Keyed by (date, type): deduplicates repeated records and gives a stable sort order.
    undisclosed = {
        (event.event_date, event.event_type): event
        for event in records
        if in_lookback(event.event_date, application_date, lookback_months)
        and (event.event_date, event.event_type) not in disclosed
    }
    return [undisclosed[key] for key in sorted(undisclosed)]
