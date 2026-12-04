"""Suite-wide pytest configuration.

Fixtures shared by every test package live here. Fakes live in ``tests/fakes``.

Tracing: the same ``configure_tracing`` the CLI uses runs once per process (so once per xdist
worker), with a SimpleSpanProcessor feeding an in-memory exporter. langsmith runs in OTel-only
mode, so span tests run offline and nothing is ever sent to LangSmith.
"""

import os
from collections.abc import Callable
from pathlib import Path

import pytest
from dotenv import dotenv_values
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from underwriting.ports.llm import LLMClient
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


ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="session")
def real_llm() -> LLMClient:
    """Claude on Foundry via LiteLLM for ``test_real_`` tests; skips when the keys are missing.

    Keys come from the environment, else from .env, read without changing ``os.environ`` so the
    fast tests never see them.
    """
    # Imported here: LiteLLM's import-time warnings would otherwise land on every fast run.
    from underwriting.adapters.litellm_client import (
        API_BASE_VAR,
        API_KEY_VAR,
        LiteLLMClient,
        build_router,
        load_routes,
    )

    from_file = {name: value for name, value in dotenv_values(ROOT / ".env").items() if value}
    environ = {**from_file, **os.environ}
    missing = [name for name in (API_KEY_VAR, API_BASE_VAR) if not environ.get(name, "").strip()]
    if missing:
        pytest.skip(f"{', '.join(missing)} not set: real-model tests need Foundry keys")
    return LiteLLMClient(build_router(load_routes(ROOT / "config" / "llm_routes.yaml"), environ))


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    # pytest exits 5 when nothing is collected or everything is deselected. That is the
    # normal state of a marker-filtered run (e.g. `-m slow` before any slow test exists),
    # so treat it as success rather than failing CI and the pre-commit hook.
    if exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED:
        session.exitstatus = pytest.ExitCode.OK
