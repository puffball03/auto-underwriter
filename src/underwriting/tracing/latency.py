"""Latency statistics for the Part 4 analysis, computed from course-format trace records.

Percentiles interpolate linearly between ranks (NumPy's default method). A case's wall time
runs from its first agent's start to its last agent's end, so it covers the pipeline itself
(graph overhead and the SQLite upserts between agents included) but not process start-up.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class LatencySummary:
    n: int
    p50: float
    p95: float
    max: float


def percentile(values: Sequence[float], q: float) -> float:
    """The ``q`` quantile (0 to 1) of ``values``, interpolating linearly between ranks."""
    if not values:
        raise ValueError("percentile of no values")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be between 0 and 1, got {q}")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q
    below = int(rank)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + (ordered[above] - ordered[below]) * (rank - below)


def summarize(values: Sequence[float]) -> LatencySummary:
    return LatencySummary(
        n=len(values),
        p50=percentile(values, 0.5),
        p95=percentile(values, 0.95),
        max=max(values),
    )


def _start_ms(record: Mapping[str, Any]) -> float:
    return datetime.fromisoformat(record["timestamp"]).timestamp() * 1000


def case_wall_ms(records: Iterable[Mapping[str, Any]]) -> float:
    """Milliseconds from the first agent's start to the last agent's end."""
    spans = [(_start_ms(record), float(record["duration_ms"])) for record in records]
    if not spans:
        raise ValueError("case wall time of no records")
    first_start = min(start for start, _ in spans)
    last_end = max(start + duration for start, duration in spans)
    return last_end - first_start
