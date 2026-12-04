"""One tracing setup, shared by the CLI and the tests.

Our TracerProvider is registered globally first, then the langsmith client is built in code with
``tracing_mode="otel"`` and handed that provider, so langsmith never creates its own OTLP
provider. No API key is set and runs never go to the LangSmith API: every ``@traceable`` and
LangGraph run becomes an OpenTelemetry span on our provider, and nothing leaves the machine.

Every run's inputs and outputs pass through one ``Redactor`` (langsmith's ``hide_inputs`` and
``hide_outputs``) first, so applicant PII is hashed before any exporter sees a span.
"""

import threading
from dataclasses import dataclass
from typing import Any, cast

from langsmith import Client
from langsmith.run_trees import configure
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter

from underwriting.tracing.redaction import Redactor

_lock = threading.Lock()
_client: Client | None = None
_redactor: Redactor | None = None


@dataclass(frozen=True)
class TracingHandle:
    provider: TracerProvider
    client: Client
    tracing_mode: str | None
    redactor: Redactor

    def flush(self) -> None:
        """Hand langsmith's queued runs to OTel, then export every finished span.

        The CLI calls this before exit: both stages export on background threads.
        """
        self.client.flush()
        self.provider.force_flush()


def _global_provider() -> TracerProvider:
    current = trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        return current  # already set up in this process (OTel allows setting it only once)
    provider = TracerProvider()
    trace.set_tracer_provider(provider)
    return provider


def configure_tracing(*exporters: SpanExporter, simple: bool = False) -> TracingHandle:
    """Register the global provider (once), attach ``exporters``, and point langsmith at it.

    ``simple=True`` exports each span as it ends (tests); the default batches (CLI).
    Calling it again reuses the same provider, client and redactor and only adds exporters.
    The redactor's salt comes from ``TRACE_REDACTION_SALT`` (random per process without it).
    """
    global _client, _redactor
    with _lock:
        provider = _global_provider()
        if _client is not None:
            # Hand queued runs to the processors already attached, so a newly added exporter
            # only sees runs that start after it was added.
            _client.flush()
            provider.force_flush()
        for exporter in exporters:
            processor = SimpleSpanProcessor(exporter) if simple else BatchSpanProcessor(exporter)
            provider.add_span_processor(processor)
        if _client is None or _redactor is None:
            _redactor = Redactor.from_env()
            # cast: langsmith types this parameter with a stand-in class it defines for installs
            # without OTel, which pyright cannot match to the SDK's TracerProvider.
            _client = Client(
                tracing_mode="otel",
                otel_tracer_provider=cast(Any, provider),
                hide_inputs=_redactor,
                hide_outputs=_redactor,
            )
            configure(client=_client, enabled=True)
        return TracingHandle(
            provider=provider,
            client=_client,
            tracing_mode=getattr(_client, "_tracing_mode", None),
            redactor=_redactor,
        )
