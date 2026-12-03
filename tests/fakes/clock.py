"""Clock fakes: time moves only when a test (or the sleeper) says so."""

from datetime import datetime, timedelta


class FakeClock:
    """Wall and monotonic time that move together, and only on ``advance``."""

    def __init__(self, start: datetime) -> None:
        if start.tzinfo is None:
            raise ValueError("FakeClock needs a timezone-aware start, like production wall time")
        self._now = start
        self._elapsed = 0.0

    def now(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return self._elapsed

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("FakeClock cannot move backwards")
        self._now += timedelta(seconds=seconds)
        self._elapsed += seconds


class FakeSleeper:
    """A sleep function that returns at once but advances the clock, so backoff spends budget."""

    def __init__(self, clock: FakeClock) -> None:
        self._clock = clock
        self.sleeps: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self._clock.advance(seconds)

    @property
    def total_slept(self) -> float:
        return sum(self.sleeps)
