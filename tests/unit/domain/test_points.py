from datetime import date
from pathlib import Path

import pytest

from underwriting.domain.models import DrivingEvent, EventType
from underwriting.domain.points import load_points_schedule, points_for_driver

POINTS_FILE = Path(__file__).parents[3] / "config" / "nj_points.yaml"
SCHEDULE = load_points_schedule(POINTS_FILE)

APPLICATION_DATE = date(2026, 12, 1)
# 36 months before APPLICATION_DATE; the window includes this day.
LOOKBACK_START = date(2023, 12, 1)
MID_WINDOW = date(2026, 6, 1)

# One row per line of the plan's points schedule.
SCHEDULE_ROWS = [
    (EventType.AT_FAULT_ACCIDENT, 5),
    (EventType.RECKLESS_DRIVING, 5),
    (EventType.SPEEDING_15_PLUS, 4),
    (EventType.SPEEDING_1_TO_14, 2),
    (EventType.CARELESS_DRIVING, 2),
    (EventType.FAILURE_TO_YIELD, 2),
    (EventType.IMPROPER_PASSING, 2),
    (EventType.NON_AT_FAULT_ACCIDENT, 0),
    (EventType.COMPREHENSIVE_CLAIM, 0),
]

VALID_SCHEDULE_YAML = """\
lookback_months: 36
points:
  at_fault_accident: 5
  reckless_driving: 5
  speeding_15_plus: 4
  speeding_1_to_14: 2
  careless_driving: 2
  failure_to_yield: 2
  improper_passing: 2
  non_at_fault_accident: 0
  comprehensive_claim: 0
disqualifiers: [dui]
"""


def _event(event_type: EventType, on: date = MID_WINDOW) -> DrivingEvent:
    return DrivingEvent(event_date=on, event_type=event_type)


def _points(
    records: tuple[DrivingEvent, ...] = (),
    disclosures: tuple[DrivingEvent, ...] = (),
    application_date: date = APPLICATION_DATE,
) -> int:
    return points_for_driver(
        records=records,
        disclosures=disclosures,
        application_date=application_date,
        schedule=SCHEDULE,
    )


def _write_schedule(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "nj_points.yaml"
    path.write_text(text)
    return path


# ---------- schedule ----------
@pytest.mark.parametrize(
    ("event_type", "expected"), SCHEDULE_ROWS, ids=[row[0].value for row in SCHEDULE_ROWS]
)
def test_points_single_event_scores_its_schedule_value(event_type: EventType, expected: int):
    assert _points(records=(_event(event_type),)) == expected


def test_points_dui_adds_no_points():
    # DUI is a hard disqualifier handled by eligibility, not a points event.
    assert _points(records=(_event(EventType.DUI),)) == 0


def test_points_no_events_is_zero():
    assert _points() == 0


# ---------- union of records and disclosures ----------
def test_points_undisclosed_mvr_event_is_counted():
    assert _points(records=(_event(EventType.SPEEDING_1_TO_14),), disclosures=()) == 2


def test_points_disclosed_event_missing_from_mvr_is_counted():
    # Omitting an event can never lower points, and neither can a record the MVR lacks.
    assert _points(records=(), disclosures=(_event(EventType.SPEEDING_1_TO_14),)) == 2


def test_points_event_in_both_sources_is_counted_once():
    accident = _event(EventType.AT_FAULT_ACCIDENT)

    points = _points(records=(accident,), disclosures=(accident,))

    assert points == 5


def test_points_same_date_different_type_is_counted_twice():
    records = (_event(EventType.SPEEDING_1_TO_14),)
    disclosures = (_event(EventType.CARELESS_DRIVING),)

    points = _points(records=records, disclosures=disclosures)

    assert points == 4


def test_points_same_type_different_date_is_counted_twice():
    records = (_event(EventType.SPEEDING_1_TO_14, on=date(2025, 3, 1)),)
    disclosures = (_event(EventType.SPEEDING_1_TO_14, on=date(2025, 9, 1)),)

    points = _points(records=records, disclosures=disclosures)

    assert points == 4


def test_points_events_from_both_sources_add_up():
    # APP-0003: an at-fault accident on the MVR plus disclosed minor speeding reaches 7.
    records = (_event(EventType.AT_FAULT_ACCIDENT),)
    disclosures = (_event(EventType.SPEEDING_1_TO_14, on=date(2025, 2, 1)),)

    points = _points(records=records, disclosures=disclosures)

    assert points == 7


# ---------- 36-month lookback ----------
def test_points_event_day_before_lookback_start_is_ignored():
    assert _points(records=(_event(EventType.AT_FAULT_ACCIDENT, on=date(2023, 11, 30)),)) == 0


def test_points_event_on_lookback_start_is_counted():
    assert _points(records=(_event(EventType.AT_FAULT_ACCIDENT, on=LOOKBACK_START),)) == 5


def test_points_event_day_after_lookback_start_is_counted():
    assert _points(records=(_event(EventType.AT_FAULT_ACCIDENT, on=date(2023, 12, 2)),)) == 5


def test_points_event_on_application_date_is_counted():
    assert _points(records=(_event(EventType.AT_FAULT_ACCIDENT, on=APPLICATION_DATE),)) == 5


def test_points_event_after_application_date_is_ignored():
    assert _points(records=(_event(EventType.AT_FAULT_ACCIDENT, on=date(2026, 12, 2)),)) == 0


def test_points_lookback_from_leap_day_starts_on_february_28():
    # 2025-02-29 does not exist, so 36 months before 2028-02-29 clamps to 2025-02-28.
    event = _event(EventType.AT_FAULT_ACCIDENT, on=date(2025, 2, 28))

    points = _points(records=(event,), application_date=date(2028, 2, 29))

    assert points == 5


def test_points_lookback_from_leap_day_ignores_february_27():
    event = _event(EventType.AT_FAULT_ACCIDENT, on=date(2025, 2, 27))

    points = _points(records=(event,), application_date=date(2028, 2, 29))

    assert points == 0


# ---------- load_points_schedule ----------
def test_load_points_schedule_reads_lookback_months():
    assert SCHEDULE.lookback_months == 36


def test_load_points_schedule_valid_file_loads(tmp_path: Path):
    # Sanity check for the invalid-file tests below: they each change one line of this text.
    path = _write_schedule(tmp_path, VALID_SCHEDULE_YAML)

    schedule = load_points_schedule(path)

    assert schedule.points[EventType.AT_FAULT_ACCIDENT] == 5


def test_load_points_schedule_event_type_missing_raises(tmp_path: Path):
    path = _write_schedule(tmp_path, VALID_SCHEDULE_YAML.replace("  improper_passing: 2\n", ""))

    with pytest.raises(ValueError, match="improper_passing"):
        load_points_schedule(path)


def test_load_points_schedule_event_in_points_and_disqualifiers_raises(tmp_path: Path):
    path = _write_schedule(
        tmp_path,
        VALID_SCHEDULE_YAML.replace(
            "disqualifiers: [dui]", "disqualifiers: [dui, reckless_driving]"
        ),
    )

    with pytest.raises(ValueError, match="reckless_driving"):
        load_points_schedule(path)


def test_load_points_schedule_negative_points_raises(tmp_path: Path):
    path = _write_schedule(
        tmp_path, VALID_SCHEDULE_YAML.replace("careless_driving: 2", "careless_driving: -2")
    )

    with pytest.raises(ValueError, match="careless_driving"):
        load_points_schedule(path)


def test_load_points_schedule_unknown_event_type_raises(tmp_path: Path):
    path = _write_schedule(
        tmp_path,
        VALID_SCHEDULE_YAML.replace(
            "  comprehensive_claim: 0\n", "  comprehensive_claim: 0\n  texting: 3\n"
        ),
    )

    with pytest.raises(ValueError, match="texting"):
        load_points_schedule(path)
