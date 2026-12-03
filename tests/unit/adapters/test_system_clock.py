from underwriting.adapters.system_clock import SystemClock
from underwriting.ports.clock import Clock


def test_system_clock_satisfies_protocol():
    clock: Clock = SystemClock()

    assert isinstance(clock, Clock)


def test_system_clock_now_is_timezone_aware():
    assert SystemClock().now().tzinfo is not None


def test_system_clock_monotonic_never_goes_backwards():
    clock = SystemClock()
    first = clock.monotonic()

    second = clock.monotonic()

    assert second >= first
