"""Capturing agent-trace's spans in memory, for your tests and for this project's own.

    from agent_trace.testing import capture_spans

    def test_the_agent_looks_up_the_order() -> None:
        with capture_spans() as spans:
            run_agent("Where is order QB-1042?")
        assert spans.one("execute_tool get_order").attributes["gen_ai.tool.name"] == "get_order"

No collector, no network: OpenTelemetry's in-memory exporter behind a simple span processor, so a
span is there as soon as it ends. The global tracer provider is not touched.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_trace import config
from agent_trace.instrument import use_tracer_provider


class CapturedSpans:
    def __init__(self, exporter: InMemorySpanExporter, provider: TracerProvider) -> None:
        self.exporter = exporter
        self.provider = provider

    @property
    def spans(self) -> list[ReadableSpan]:
        """Finished spans, in the order they ended (children before their parents)."""
        return list(self.exporter.get_finished_spans())

    def named(self, name: str) -> list[ReadableSpan]:
        return [span for span in self.spans if span.name == name]

    def one(self, name: str) -> ReadableSpan:
        found = self.named(name)
        if len(found) != 1:
            names = [span.name for span in self.spans]
            raise AssertionError(f"expected one span named {name!r}, found {len(found)}: {names}")
        return found[0]

    def children(self, parent: ReadableSpan) -> list[ReadableSpan]:
        """``parent``'s direct children, in the order they started."""
        parent_id = parent.context.span_id if parent.context else None
        kids = [s for s in self.spans if s.parent is not None and s.parent.span_id == parent_id]
        return sorted(kids, key=lambda s: s.start_time or 0)

    def clear(self) -> None:
        self.exporter.clear()


@contextmanager
def capture_spans(
    settings: config.Settings | None = None,
    provider: TracerProvider | None = None,
) -> Iterator[CapturedSpans]:
    """agent-trace's spans go to memory inside this block. ``settings`` (content capture,
    redaction) apply inside it too; without them, the defaults: content off, redaction on."""
    exporter = InMemorySpanExporter()
    provider = provider or TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with use_tracer_provider(provider), config.use_settings(settings or config.Settings()):
        yield CapturedSpans(exporter, provider)
