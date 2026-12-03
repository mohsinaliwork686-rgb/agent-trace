"""Where spans go: a JSON lines file, an OTLP endpoint, the console; and ``configure()``.

- ``JsonLinesSpanExporter`` appends one OTLP/JSON export request per batch to a file (see
  otlp_json.py), the format of the Collector's file exporter. The viewer reads it.
- ``CostingSpanExporter`` wraps any exporter and adds ``agent_trace.cost.usd`` to finished
  inference spans that have token usage and a known model but no cost yet, whoever made them. The
  Anthropic SDK's own ``anthropic.messages.create`` spans get a cost this way.
- ``configure()`` builds a tracer provider with a service name, head sampling and those exporters,
  and registers it, so the SDK's spans and agent-trace's land in the same place.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

from agent_trace import attributes as attr
from agent_trace import config, cost, instrument
from agent_trace.cost import ModelPrice, Usage
from agent_trace.otlp_json import encode

log = logging.getLogger("agent_trace")


class JsonLinesSpanExporter(SpanExporter):
    """Appends each batch of spans to ``path`` as one line of OTLP/JSON."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if not spans:
            return SpanExportResult.SUCCESS
        try:
            line = encode(spans).to_json()
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as file:
                    file.write(line + "\n")
        except (OSError, ValueError):
            log.exception("could not write spans to %s", self.path)
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


def usage_from_attributes(attributes: Mapping[str, object]) -> Usage | None:
    """A span's token usage, read back from the conventions' attributes."""

    def count(name: str) -> int | None:
        value = attributes.get(name)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    inputs = count(attr.GEN_AI_USAGE_INPUT_TOKENS)
    outputs = count(attr.GEN_AI_USAGE_OUTPUT_TOKENS)
    if inputs is None and outputs is None:
        return None
    return Usage(
        input_tokens=inputs or 0,
        output_tokens=outputs or 0,
        cache_read_tokens=count(attr.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS) or 0,
        cache_write_tokens=count(attr.GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS) or 0,
        cache_write_5m_tokens=count(attr.ANTHROPIC_CACHE_WRITE_5M_TOKENS),
        cache_write_1h_tokens=count(attr.ANTHROPIC_CACHE_WRITE_1H_TOKENS),
    )


def with_cost(span: ReadableSpan) -> ReadableSpan:
    """``span`` with its cost added, or ``span`` itself when it has one, or can't have one."""
    attributes = dict(span.attributes or {})
    if attributes.get(attr.GEN_AI_OPERATION_NAME) not in attr.INFERENCE_OPERATIONS:
        return span
    if attr.COST_USD in attributes:
        return span
    usage = usage_from_attributes(attributes)
    model = attributes.get(attr.GEN_AI_RESPONSE_MODEL) or attributes.get(attr.GEN_AI_REQUEST_MODEL)
    if usage is None or not isinstance(model, str):
        return span
    priced = cost.cost_of(model, usage)
    if priced is None:
        return span
    attributes[attr.COST_USD] = float(priced.usd)
    if priced.assumptions:
        attributes[attr.COST_ASSUMED] = list(priced.assumptions)
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=attributes,
        events=span.events,
        links=span.links,
        kind=span.kind,
        status=span.status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


class CostingSpanExporter(SpanExporter):
    """Adds a cost to inference spans that lack one, then hands every span to ``inner``."""

    def __init__(self, inner: SpanExporter) -> None:
        self.inner = inner

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        priced = []
        for span in spans:
            try:
                priced.append(with_cost(span))
            except Exception:  # a span we can't price still goes out as it was
                log.debug("could not price span %s", span.name, exc_info=True)
                priced.append(span)
        return self.inner.export(priced)

    def shutdown(self) -> None:
        self.inner.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self.inner.force_flush(timeout_millis)


def otlp_exporter(endpoint: str | None, headers: Mapping[str, str] | None = None) -> SpanExporter:
    """The official OTLP/HTTP exporter. ``endpoint`` is the collector's base URL (as in
    ``OTEL_EXPORTER_OTLP_ENDPOINT``); ``/v1/traces`` is added unless it is already there."""
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    except ImportError:  # pragma: no cover - depends on the install
        raise RuntimeError("OTLP export needs the extra: pip install 'agent-trace[otlp]'") from None
    if endpoint is None:
        return OTLPSpanExporter(headers=dict(headers) if headers else None)
    url = endpoint.rstrip("/")
    if not url.endswith("/v1/traces"):
        url += "/v1/traces"
    return OTLPSpanExporter(endpoint=url, headers=dict(headers) if headers else None)


@dataclass
class Tracing:
    """What ``configure()`` set up."""

    provider: TracerProvider
    registered_globally: bool

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self.provider.force_flush(timeout_millis)

    def shutdown(self) -> None:
        """Flush and stop every exporter. Call it before the process exits."""
        self.provider.shutdown()
        if not self.registered_globally:
            instrument.set_tracer_provider(None)


def configure(
    *,
    service_name: str = "agent-trace",
    json_path: str | os.PathLike[str] | None = None,
    otlp_endpoint: str | None = None,
    otlp_headers: Mapping[str, str] | None = None,
    console: bool = False,
    capture_content: bool | None = None,
    redact: bool = True,
    max_content_chars: int = 4000,
    sample_ratio: float = 1.0,
    prices: Mapping[str, ModelPrice] | None = None,
    batch: bool = True,
    register: bool = True,
) -> Tracing:
    """Set up tracing for a process with nothing else set up.

    Spans go to ``json_path`` (OTLP/JSON lines), to ``otlp_endpoint`` (or to
    ``OTEL_EXPORTER_OTLP_ENDPOINT`` when that is set), and to the console if asked. Content
    capture follows ``capture_content``, or ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`` when
    it's ``None``. ``sample_ratio`` keeps that share of traces, whole. ``prices`` adds models to the
    price table. With ``register`` the provider becomes the global one, so other instrumentation
    (the Anthropic SDK's) uses it too; if a global provider is already set, it is left alone and
    only agent-trace's spans go to this one.
    """
    capture = config.capture_from_env(os.environ) if capture_content is None else capture_content
    config.set_settings(
        config.Settings(capture_content=capture, redact=redact, max_content_chars=max_content_chars)
    )
    cost.set_prices(prices)

    provider = TracerProvider(
        resource=Resource.create({"service.name": service_name}),
        sampler=ParentBased(TraceIdRatioBased(sample_ratio)),
    )
    exporters: list[SpanExporter] = []
    if json_path is not None:
        exporters.append(JsonLinesSpanExporter(json_path))
    env_endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or os.environ.get(
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"
    )
    if otlp_endpoint is not None or env_endpoint:
        exporters.append(otlp_exporter(otlp_endpoint, otlp_headers))
    if console:
        exporters.append(ConsoleSpanExporter())
    for exporter in exporters:
        wrapped = CostingSpanExporter(exporter)
        provider.add_span_processor(
            BatchSpanProcessor(wrapped) if batch else SimpleSpanProcessor(wrapped)
        )

    registered = False
    if register:
        current = trace.get_tracer_provider()
        if isinstance(current, trace.ProxyTracerProvider):
            trace.set_tracer_provider(provider)
            instrument.set_tracer_provider(None)
            registered = True
        else:
            log.warning(
                "a tracer provider is already registered; agent-trace's spans go to its own "
                "provider, and other libraries' spans stay where they were"
            )
    if not registered:
        instrument.set_tracer_provider(provider)
    return Tracing(provider=provider, registered_globally=registered)
