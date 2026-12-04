"""Latency statistics for the Part 4 analysis: percentiles, summaries and a case's wall time.

Percentiles interpolate linearly between ranks (NumPy's default method), so p95 of a small
sample sits between its two largest values rather than snapping to the maximum.
"""

from typing import Any

import pytest

from underwriting.tracing.latency import LatencySummary, case_wall_ms, percentile, summarize

FOUR = [100.0, 200.0, 300.0, 400.0]


def _record(timestamp: str, duration_ms: float) -> dict[str, Any]:
    return {"timestamp": timestamp, "duration_ms": duration_ms}


# A 1 s step at 10:00:00, then a 2 s step starting 1.5 s in: the case ends at 3.5 s.
SEQUENTIAL = [
    _record("2026-12-03T10:00:00Z", 1_000.0),
    _record("2026-12-03T10:00:01.500000Z", 2_000.0),
]
# A 3 s step with a 0.5 s step inside it (from 1 s to 1.5 s): the case still ends at 3 s.
OVERLAPPING = [
    _record("2026-12-03T10:00:00Z", 3_000.0),
    _record("2026-12-03T10:00:01Z", 500.0),
]


# ---------- percentile ----------
def test_percentile_of_one_value_is_that_value():
    assert percentile([4.0], 0.95) == 4.0


def test_percentile_median_of_an_odd_count_is_the_middle_value():
    assert percentile([3.0, 1.0, 2.0], 0.5) == 2.0


def test_percentile_median_of_an_even_count_interpolates():
    assert percentile(FOUR, 0.5) == pytest.approx(250.0)


def test_percentile_p95_interpolates_between_the_two_largest_values():
    # Nine values: rank 0.95 * 8 = 7.6, so 60% of the way from the 8th to the 9th value.
    assert percentile([float(n) for n in range(1, 10)], 0.95) == pytest.approx(8.6)


def test_percentile_p100_is_the_maximum():
    assert percentile(FOUR, 1.0) == 400.0


def test_percentile_p0_is_the_minimum():
    assert percentile(FOUR, 0.0) == 100.0


def test_percentile_does_not_reorder_its_input():
    values = [3.0, 1.0, 2.0]

    percentile(values, 0.5)

    assert values == [3.0, 1.0, 2.0]


def test_percentile_of_no_values_raises():
    with pytest.raises(ValueError, match="no values"):
        percentile([], 0.5)


@pytest.mark.parametrize("q", [-0.1, 1.1], ids=["below-zero", "above-one"])
def test_percentile_outside_zero_to_one_raises(q: float):
    with pytest.raises(ValueError, match="between 0 and 1"):
        percentile(FOUR, q)


# ---------- summarize ----------
def test_summarize_reports_the_median():
    assert summarize(FOUR).p50 == pytest.approx(250.0)


def test_summarize_reports_the_95th_percentile():
    assert summarize(FOUR).p95 == pytest.approx(385.0)


def test_summarize_reports_the_maximum():
    assert summarize(FOUR).max == 400.0


def test_summarize_reports_the_sample_size():
    assert summarize(FOUR).n == 4


def test_summarize_returns_a_latency_summary():
    assert isinstance(summarize(FOUR), LatencySummary)


# ---------- case wall time ----------
def test_case_wall_ms_spans_the_first_start_to_the_last_end():
    assert case_wall_ms(SEQUENTIAL) == pytest.approx(3_500.0)


def test_case_wall_ms_ignores_record_order():
    assert case_wall_ms(list(reversed(SEQUENTIAL))) == pytest.approx(3_500.0)


def test_case_wall_ms_counts_a_step_inside_another_once():
    assert case_wall_ms(OVERLAPPING) == pytest.approx(3_000.0)


def test_case_wall_ms_of_a_single_step_is_its_duration():
    assert case_wall_ms([_record("2026-12-03T10:00:00Z", 1_234.5)]) == pytest.approx(1_234.5)


def test_case_wall_ms_of_no_records_raises():
    with pytest.raises(ValueError, match="no records"):
        case_wall_ms([])
