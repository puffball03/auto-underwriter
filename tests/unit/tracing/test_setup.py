"""Tracing setup: one function, shared by the CLI and the tests, configured in code."""

from langsmith import traceable
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from underwriting.tracing.setup import configure_tracing


@traceable(name="probe_step")
def _probe(value: int) -> int:
    return value + 1


def test_configure_tracing_registers_an_sdk_provider_globally():
    handle = configure_tracing(InMemorySpanExporter(), simple=True)

    assert trace.get_tracer_provider() is handle.provider


def test_configure_tracing_provider_is_an_sdk_provider():
    assert isinstance(
        configure_tracing(InMemorySpanExporter(), simple=True).provider, TracerProvider
    )


def test_configure_tracing_twice_reuses_the_global_provider():
    first = configure_tracing(InMemorySpanExporter(), simple=True)

    second = configure_tracing(InMemorySpanExporter(), simple=True)

    assert second.provider is first.provider


def test_configure_tracing_sends_traceable_spans_to_the_exporter():
    exporter = InMemorySpanExporter()
    handle = configure_tracing(exporter, simple=True)

    _probe(1)
    handle.flush()

    assert [span.name for span in exporter.get_finished_spans()] == ["probe_step"]


def test_configure_tracing_uses_langsmiths_otel_only_mode():
    exporter = InMemorySpanExporter()
    handle = configure_tracing(exporter, simple=True)

    _probe(1)
    handle.flush()

    assert (exporter.get_finished_spans()[0].attributes or {}).get("langsmith.span.kind") == "chain"


def test_configure_tracing_client_is_in_otel_mode():
    assert configure_tracing(InMemorySpanExporter(), simple=True).tracing_mode == "otel"
