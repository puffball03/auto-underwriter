from datetime import date

from underwriting.domain.discrepancy import find_discrepancies
from underwriting.domain.models import DrivingEvent, EventType

APPLICATION_DATE = date(2026, 12, 1)
LOOKBACK_MONTHS = 36

SPEEDING = DrivingEvent(event_date=date(2025, 6, 14), event_type=EventType.SPEEDING_1_TO_14)
ACCIDENT = DrivingEvent(event_date=date(2024, 2, 3), event_type=EventType.AT_FAULT_ACCIDENT)
DUI = DrivingEvent(event_date=date(2025, 12, 1), event_type=EventType.DUI)


def _find(
    records: tuple[DrivingEvent, ...] = (), disclosures: tuple[DrivingEvent, ...] = ()
) -> list[DrivingEvent]:
    return find_discrepancies(
        records=records,
        disclosures=disclosures,
        application_date=APPLICATION_DATE,
        lookback_months=LOOKBACK_MONTHS,
    )


# ---------- set difference ----------
def test_discrepancy_record_without_disclosure_is_flagged():
    assert _find(records=(SPEEDING,), disclosures=()) == [SPEEDING]


def test_discrepancy_record_with_matching_disclosure_is_not_flagged():
    assert _find(records=(SPEEDING,), disclosures=(SPEEDING,)) == []


def test_discrepancy_disclosure_without_record_is_not_flagged():
    # Disclosing more than the records show is not a discrepancy; points still count it.
    assert _find(records=(), disclosures=(SPEEDING,)) == []


def test_discrepancy_same_date_different_type_is_flagged():
    disclosed = DrivingEvent(event_date=SPEEDING.event_date, event_type=EventType.CARELESS_DRIVING)

    result = _find(records=(SPEEDING,), disclosures=(disclosed,))

    assert result == [SPEEDING]


def test_discrepancy_same_type_different_date_is_flagged():
    disclosed = DrivingEvent(event_date=date(2025, 6, 15), event_type=SPEEDING.event_type)

    result = _find(records=(SPEEDING,), disclosures=(disclosed,))

    assert result == [SPEEDING]


def test_discrepancy_undisclosed_dui_is_flagged():
    assert _find(records=(DUI,), disclosures=()) == [DUI]


# ---------- edges ----------
def test_discrepancy_no_events_returns_empty():
    assert _find() == []


def test_discrepancy_record_older_than_lookback_is_not_flagged():
    # Applicants disclose only the last 3 years, so an older record is not an omission.
    old = DrivingEvent(event_date=date(2023, 11, 30), event_type=EventType.AT_FAULT_ACCIDENT)

    result = _find(records=(old,), disclosures=())

    assert result == []


def test_discrepancy_duplicate_record_is_listed_once():
    assert _find(records=(SPEEDING, SPEEDING), disclosures=()) == [SPEEDING]


def test_discrepancy_results_are_sorted_by_date():
    assert _find(records=(SPEEDING, ACCIDENT), disclosures=()) == [ACCIDENT, SPEEDING]


def test_discrepancy_only_unmatched_records_are_returned():
    assert _find(records=(SPEEDING, ACCIDENT), disclosures=(ACCIDENT,)) == [SPEEDING]
