from datetime import UTC, datetime, timedelta

import pytest

from tests.fakes.clock import FakeClock, FakeSleeper
from underwriting.ports.clock import Clock

START = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


# ---------- FakeClock ----------
def test_fake_clock_satisfies_protocol():
    clock: Clock = FakeClock(START)

    assert isinstance(clock, Clock)


def test_fake_clock_now_starts_at_given_time():
    assert FakeClock(START).now() == START


def test_fake_clock_monotonic_starts_at_zero():
    assert FakeClock(START).monotonic() == pytest.approx(0.0)


def test_fake_clock_does_not_move_on_its_own():
    clock = FakeClock(START)

    clock.now()

    assert clock.now() == START


def test_fake_clock_advance_moves_wall_time():
    clock = FakeClock(START)

    clock.advance(90)

    assert clock.now() == START + timedelta(seconds=90)


def test_fake_clock_advance_moves_monotonic_time():
    clock = FakeClock(START)

    clock.advance(61.5)

    assert clock.monotonic() == pytest.approx(61.5)


def test_fake_clock_naive_start_is_rejected():
    # Production wall time is timezone-aware; a naive fake would hide comparison bugs.
    with pytest.raises(ValueError, match="timezone"):
        FakeClock(datetime(2026, 12, 1, 9, 0))


def test_fake_clock_negative_advance_is_rejected():
    with pytest.raises(ValueError, match="backwards"):
        FakeClock(START).advance(-1)


# ---------- FakeSleeper ----------
def test_fake_sleeper_records_each_sleep():
    sleeper = FakeSleeper(FakeClock(START))

    sleeper(0.5)
    sleeper(1.0)

    assert sleeper.sleeps == [0.5, 1.0]


def test_fake_sleeper_advances_the_clock_instead_of_waiting():
    # Instant backoff that still spends the case wall budget.
    clock = FakeClock(START)
    sleeper = FakeSleeper(clock)

    sleeper(4.0)

    assert clock.monotonic() == pytest.approx(4.0)


def test_fake_sleeper_total_slept_sums_sleeps():
    sleeper = FakeSleeper(FakeClock(START))

    sleeper(0.5)
    sleeper(1.25)

    assert sleeper.total_slept == pytest.approx(1.75)
