"""Clock port, so tests control the 36-month lookback and the case wall budget."""

from datetime import datetime
from typing import Protocol, runtime_checkable


@runtime_checkable
class Clock(Protocol):
    def now(self) -> datetime:
        """Timezone-aware wall time: application dates and audit timestamps."""
        ...

    def monotonic(self) -> float:
        """Seconds from a monotonic source: the case wall budget, which wall time could skew."""
        ...
