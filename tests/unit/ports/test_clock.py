from datetime import UTC, datetime

from underwriting.ports.clock import Clock

FROZEN_NOW = datetime(2026, 12, 2, 15, 30, tzinfo=UTC)


class _FrozenClock:
    """Smallest Clock: pyright checks these signatures against the protocol in CI."""

    def now(self) -> datetime:
        return FROZEN_NOW

    def monotonic(self) -> float:
        return 0.0


class _WallOnlyClock:
    def now(self) -> datetime:
        return FROZEN_NOW


def test_clock_fake_satisfies_protocol():
    clock: Clock = _FrozenClock()

    assert isinstance(clock, Clock)


def test_clock_without_monotonic_does_not_satisfy_protocol():
    # The case wall budget needs a monotonic source; wall time can jump.
    assert not isinstance(_WallOnlyClock(), Clock)
