"""Suite-wide pytest configuration.

Fixtures shared by every test package live here. Fakes live in ``tests/fakes``.

Tracing: the same ``configure_tracing`` the CLI uses runs once per process (so once per xdist
worker), with a SimpleSpanProcessor feeding an in-memory exporter. langsmith runs in OTel-only
mode, so span tests run offline and nothing is ever sent to LangSmith.
"""

from collections.abc import Callable

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from underwriting.tracing.setup import configure_tracing

_SPANS = InMemorySpanExporter()
_TRACING = configure_tracing(_SPANS, simple=True)


@pytest.fixture
def finished_spans() -> Callable[[], list[ReadableSpan]]:
    """Returns a function giving the spans finished during this test."""
    _TRACING.flush()  # let earlier tests' spans land before clearing them
    _SPANS.clear()

    def collect() -> list[ReadableSpan]:
        _TRACING.flush()  # langsmith hands runs to OTel on a background thread
        return list(_SPANS.get_finished_spans())

    return collect


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    # pytest exits 5 when nothing is collected or everything is deselected. That is the
    # normal state of a marker-filtered run (e.g. `-m slow` before any slow test exists),
    # so treat it as success rather than failing CI and the pre-commit hook.
    if exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED:
        session.exitstatus = pytest.ExitCode.OK
