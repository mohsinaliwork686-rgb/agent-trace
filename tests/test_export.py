"""OTLP/JSON round trips, the file exporter, costs added on export, OTLP/HTTP and configure()."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
import redaction_corpus as corpus
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_trace import config, cost, instrument
from agent_trace.export import CostingSpanExporter, JsonLinesSpanExporter, configure, with_cost
from agent_trace.instrument import traced_llm, traced_run, traced_tool
from agent_trace.otlp_json import attribute_dict, encode, read_lines
from agent_trace.testing import capture_spans
from helpers import message, message_json, sdk_client


@traced_llm(provider="anthropic")
def ask(model: str = "claude-opus-5-5") -> Any:
    return message(model=model)


@traced_tool
def failing_tool(order_id: str) -> None:
    raise LookupError(f"order {order_id} not found for {corpus.EMAIL}")


@pytest.fixture(autouse=True)
def clean_state() -> Iterator[None]:
    yield
    config.set_settings(None)
    cost.set_prices(None)
    instrument.set_tracer_provider(None)


def sample_spans() -> list[Any]:
    with capture_spans(config.Settings(capture_content=True)) as spans, traced_run("agent"):
        ask()
        with pytest.raises(LookupError):
            failing_tool("QB-1042")
    return spans.spans


def test_spans_survive_a_round_trip_through_otlp_json() -> None:
    spans = sample_spans()
    line = encode(spans).to_json()
    assert "\n" not in line
    [back] = list(read_lines(line))
    decoded = [s for rs in back.resource_spans for ss in rs.scope_spans for s in ss.spans]
    assert [s.name for s in decoded] == [s.name for s in spans]
    for original, copy in zip(spans, decoded, strict=True):
        assert copy.trace_id == format(original.context.trace_id, "032x")
        assert copy.span_id == format(original.context.span_id, "016x")
        assert copy.kind == original.kind.value + 1
        assert copy.status.code == original.status.status_code.value
        expected = json.loads(json.dumps(dict(original.attributes), default=list))
        assert attribute_dict(copy.attributes) == expected
    tool = next(s for s in decoded if s.name == "execute_tool failing_tool")
    assert tool.events[0].name == "exception"
    assert "[REDACTED:email]" in attribute_dict(tool.events[0].attributes)["exception.message"]


def test_the_json_follows_the_otlp_json_rules() -> None:
    data = json.loads(encode(sample_spans()).to_json())
    resource = data["resourceSpans"][0]
    scope = resource["scopeSpans"][0]
    assert scope["scope"]["name"] == "agent_trace"
    span = scope["spans"][0]
    assert len(span["traceId"]) == 32 and len(span["spanId"]) == 16
    assert isinstance(span["startTimeUnixNano"], str)
    tokens = next(a for a in span["attributes"] if a["key"] == "gen_ai.usage.input_tokens")
    assert tokens["value"] == {"intValue": "1200"}


def test_the_file_exporter_appends_one_line_per_batch(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "trace.jsonl"
    exporter = JsonLinesSpanExporter(path)
    spans = sample_spans()
    exporter.export(spans[:1])
    exporter.export(spans[1:])
    exporter.export([])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert sum(
        len(ss.spans)
        for d in read_lines(path.read_text())
        for rs in d.resource_spans
        for ss in rs.scope_spans
    ) == len(spans)


def test_the_file_keeps_non_ascii_text_as_it_is(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    with capture_spans() as spans, traced_run("Préstamo £1,284.50"):
        pass
    JsonLinesSpanExporter(path).export(spans.spans)
    assert "Préstamo £1,284.50" in path.read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- costs on export


def sdk_spans(model: str = "claude-sonnet-5-5") -> list[Any]:
    """Spans the Anthropic SDK makes itself, priced on the way out by CostingSpanExporter."""
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(CostingSpanExporter(memory)))
    body = message_json(model=model, input_tokens=1000, output_tokens=100, cache_read=4000)
    client = sdk_client(lambda _: (200, body), open_telemetry={"tracer_provider": provider})
    client.messages.create(
        model=model, max_tokens=256, messages=[{"role": "user", "content": "hi"}]
    )
    return list(memory.get_finished_spans())


def test_the_sdks_own_spans_get_a_cost_on_the_way_out() -> None:
    [span] = sdk_spans()
    assert span.name == "anthropic.messages.create"
    attributes = dict(span.attributes or {})
    assert attributes["gen_ai.usage.input_tokens"] == 5000
    # 1,000 x $2 + 4,000 cache reads x $0.10 + 100 x $10, per million.
    assert attributes["agent_trace.cost.usd"] == pytest.approx(0.0034)


def test_spans_that_cant_or_needn_t_be_priced_go_out_unchanged() -> None:
    [unknown] = sdk_spans(model="claude-unreleased-9")
    assert "agent_trace.cost.usd" not in dict(unknown.attributes or {})
    for span in sample_spans():
        assert with_cost(span) is span  # priced already, or not an inference span


# ----------------------------------------------------------------------------- OTLP/HTTP


class Receiver(BaseHTTPRequestHandler):
    received: list[tuple[str, str, bytes]] = []

    def do_POST(self) -> None:  # noqa: N802 - the http.server API
        body = self.rfile.read(int(self.headers["Content-Length"]))
        Receiver.received.append((self.path, self.headers["Content-Type"], body))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-protobuf")
        self.end_headers()
        self.wfile.write(b"")

    def log_message(self, format: str, *args: Any) -> None:
        return None


def test_otlp_http_export_posts_protobuf_a_collector_can_read() -> None:
    Receiver.received = []
    server = HTTPServer(("127.0.0.1", 0), Receiver)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        tracing = configure(
            service_name="otlp-test",
            otlp_endpoint=f"http://127.0.0.1:{server.server_port}",
            batch=False,
            register=False,
        )
        with traced_run("agent"):
            ask()
        tracing.shutdown()
    finally:
        server.shutdown()
    paths = {path for path, _, _ in Receiver.received}
    assert paths == {"/v1/traces"}
    assert {kind for _, kind, _ in Receiver.received} == {"application/x-protobuf"}
    names = []
    for _, _, body in Receiver.received:
        request = ExportTraceServiceRequest.FromString(body)
        for resource in request.resource_spans:
            service = {a.key: a.value.string_value for a in resource.resource.attributes}
            assert service["service.name"] == "otlp-test"
            names += [s.name for ss in resource.scope_spans for s in ss.spans]
    assert sorted(names) == ["chat claude-opus-5-5", "invoke_agent agent"]


# ----------------------------------------------------------------------------- configure()


def test_configure_writes_a_file_the_viewer_can_read(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    tracing = configure(service_name="support", json_path=path, register=False)
    with traced_run("support agent"):
        ask()
    tracing.shutdown()
    [data] = list(read_lines(path.read_text()))
    resource = attribute_dict(data.resource_spans[0].resource.attributes)
    assert resource["service.name"] == "support"
    names = {s.name for ss in data.resource_spans[0].scope_spans for s in ss.spans}
    assert names == {"invoke_agent support agent", "chat claude-opus-5-5"}


def test_configure_with_a_sample_ratio_of_zero_exports_nothing(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    tracing = configure(json_path=path, sample_ratio=0.0, register=False)
    with traced_run("unsampled"):
        assert ask().usage.output_tokens == 80
    tracing.shutdown()
    assert not path.exists()


def test_configure_sets_content_capture_and_prices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(config.CAPTURE_ENV, "SPAN_ONLY")
    tracing = configure(json_path=tmp_path / "a.jsonl", register=False)
    assert config.current().capture_content is True
    tracing.shutdown()
    tracing = configure(
        json_path=tmp_path / "b.jsonl",
        capture_content=False,
        register=False,
        prices={"sim": cost.ModelPrice(input=cost.Decimal(1), output=cost.Decimal(1))},
    )
    assert config.current().capture_content is False
    assert "sim" in cost.current_table()
    tracing.shutdown()
