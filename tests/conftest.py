"""Suite-wide pytest configuration.

Fixtures shared by every test package live here. Fakes live in ``tests/fakes``.

Tracing: langsmith runs in OTel-only mode for the whole suite, exporting into an in-memory
exporter, so span tests run offline and nothing is ever sent to LangSmith. The env vars are set
before anything imports langsmith, because langsmith caches them on first read.
"""

import os

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_OTEL_ENABLED"] = "true"
os.environ["LANGSMITH_OTEL_ONLY"] = "true"  # never post runs to the LangSmith API

from collections.abc import Callable

import pytest
from langsmith.run_trees import get_cached_client
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

_SPANS = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(_SPANS))
trace.set_tracer_provider(_provider)  # once per process (each xdist worker has its own)


@pytest.fixture
def finished_spans() -> Callable[[], list[ReadableSpan]]:
    """Returns a function giving the spans finished during this test, in end order."""
    get_cached_client().flush()  # let earlier tests' spans land before clearing them
    _SPANS.clear()

    def collect() -> list[ReadableSpan]:
        get_cached_client().flush()  # langsmith hands runs to OTel on a background thread
        return list(_SPANS.get_finished_spans())

    return collect


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    # pytest exits 5 when nothing is collected or everything is deselected. That is the
    # normal state of a marker-filtered run (e.g. `-m slow` before any slow test exists),
    # so treat it as success rather than failing CI and the pre-commit hook.
    if exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED:
        session.exitstatus = pytest.ExitCode.OK
