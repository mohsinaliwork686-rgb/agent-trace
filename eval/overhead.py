"""How much a traced call costs: the decorators' overhead, measured.

Each scenario calls a function many times in a tight loop, times the loop with
``time.perf_counter_ns``, repeats it, and keeps the median round (the median ignores the round
where the machine did something else). The same loop over the undecorated function is subtracted,
so the number is what tracing adds to one call.

Two numbers per recording scenario:

- **inline**: what the calling code waits for, per call. With a batch processor the export happens
  on a background thread, so this is the cost an agent actually feels.
- **with export**: the loop plus ``force_flush()`` (every span encoded and written), per call: the
  whole cost of a span, wherever it is paid.

OpenTelemetry's batch processor drops spans when its queue is full (2,048 by default), and a tight
loop fills it, so the processor here gets a queue big enough for every span of a round: the
measurement is of exporting spans, not of dropping them.

    python eval/overhead.py            # 20,000 calls x 7 rounds, to results/overhead-py3.X.json
    python eval/overhead.py --quick    # a smoke run; writes results/overhead-sample.json
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from anthropic.types import Message
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF

from agent_trace import config, instrument, traced_llm, traced_tool
from agent_trace.export import CostingSpanExporter, JsonLinesSpanExporter

RESULTS = Path(__file__).resolve().parent / "results"

MESSAGE = Message.model_validate(
    {
        "id": "msg_bench",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": "The helmet can't be refunded once worn."}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 1400,
            "output_tokens": 120,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
    }
)
PROMPT = [{"role": "user", "content": "Can I return the helmet from order QB-1042? I wore it."}]


def tool_plain(order_id: str) -> str:
    return order_id


@traced_tool
def tool_traced(order_id: str) -> str:
    return order_id


TOOL_ATTRIBUTES: dict[str, str | int] = {
    "gen_ai.operation.name": "execute_tool",
    "gen_ai.tool.name": "tool_traced",
    "gen_ai.tool.type": "function",
    "agent_trace.attempt": 1,
}


def tool_bare_otel(order_id: str) -> str:
    """The same tool inside a bare OpenTelemetry span with the same attributes: the share of the
    cost that is OpenTelemetry's own, whatever library makes the span."""
    with instrument.tracer().start_as_current_span(
        "execute_tool tool_traced", attributes=TOOL_ATTRIBUTES
    ):
        return order_id


def llm_plain(messages: list[dict[str, str]], model: str = "claude-opus-5-5") -> Message:
    return MESSAGE


@traced_llm(provider="anthropic")
def llm_traced(messages: list[dict[str, str]], model: str = "claude-opus-5-5") -> Message:
    return MESSAGE


def call_tool(fn: Callable[[str], str]) -> Callable[[], object]:
    return lambda: fn("QB-1042")


def call_llm(fn: Callable[..., Message]) -> Callable[[], object]:
    return lambda: fn(PROMPT)


@dataclass
class Scenario:
    name: str
    what: str
    #: Makes the provider (or None for no provider at all) and its processor, per round.
    setup: Callable[[int], tuple[TracerProvider | None, SpanProcessor | None]]
    traced: Callable[[], object]
    plain: Callable[[], object]
    capture_content: bool = False


@dataclass
class Result:
    name: str
    what: str
    plain_ns: float
    traced_ns: float
    inline_overhead_ns: float
    with_export_overhead_ns: float | None


def no_provider(calls: int) -> tuple[TracerProvider | None, SpanProcessor | None]:
    return None, None


def sampled_out(calls: int) -> tuple[TracerProvider | None, SpanProcessor | None]:
    return TracerProvider(sampler=ALWAYS_OFF), None


def json_file(calls: int) -> tuple[TracerProvider | None, SpanProcessor | None]:
    path = Path(tempfile.mkdtemp(prefix="agent-trace-bench-")) / "bench.jsonl"
    exporter = CostingSpanExporter(JsonLinesSpanExporter(path))
    processor = BatchSpanProcessor(
        exporter, max_queue_size=max(calls + 1, 2048), schedule_delay_millis=200
    )
    provider = TracerProvider()
    provider.add_span_processor(processor)
    return provider, processor


def in_memory(calls: int) -> tuple[TracerProvider | None, SpanProcessor | None]:
    processor = SimpleSpanProcessor(InMemorySpanExporter())
    provider = TracerProvider()
    provider.add_span_processor(processor)
    return provider, processor


SCENARIOS = [
    Scenario(
        "tool, no tracer provider",
        "@traced_tool when the application has set up no tracing: the API's no-op spans",
        no_provider,
        call_tool(tool_traced),
        call_tool(tool_plain),
    ),
    Scenario(
        "tool, sampled out",
        "@traced_tool under a provider that samples the trace out (non-recording spans)",
        sampled_out,
        call_tool(tool_traced),
        call_tool(tool_plain),
    ),
    Scenario(
        "tool, batch to JSON file",
        "@traced_tool recorded, batch processor, OTLP/JSON lines file (what configure() sets up)",
        json_file,
        call_tool(tool_traced),
        call_tool(tool_plain),
    ),
    Scenario(
        "reference: a bare OpenTelemetry span",
        "no agent-trace: start_as_current_span with the same attributes, batch to JSON file",
        json_file,
        call_tool(tool_bare_otel),
        call_tool(tool_plain),
    ),
    Scenario(
        "tool, in-memory",
        "@traced_tool recorded, simple processor, in-memory exporter (the test setup)",
        in_memory,
        call_tool(tool_traced),
        call_tool(tool_plain),
    ),
    Scenario(
        "model call, batch to JSON file",
        "@traced_llm reading a Claude Message: usage, cost, model; content off (the default)",
        json_file,
        call_llm(llm_traced),
        call_llm(llm_plain),
    ),
    Scenario(
        "model call, content on, redacted",
        "@traced_llm with content capture on: the prompt and answer recorded and redacted",
        json_file,
        call_llm(llm_traced),
        call_llm(llm_plain),
        capture_content=True,
    ),
]


def loop_ns(fn: Callable[[], object], calls: int) -> int:
    started = time.perf_counter_ns()
    for _ in range(calls):
        fn()
    return time.perf_counter_ns() - started


def measure(scenario: Scenario, calls: int, rounds: int) -> Result:
    plain, traced, exported = [], [], []
    settings = config.Settings(capture_content=scenario.capture_content)
    for _ in range(rounds):
        provider, processor = scenario.setup(calls)
        instrument.set_tracer_provider(provider)
        with config.use_settings(settings):
            gc.collect()
            plain.append(loop_ns(scenario.plain, calls) / calls)
            gc.collect()
            elapsed = loop_ns(scenario.traced, calls)
            traced.append(elapsed / calls)
            if processor is not None:
                flush_started = time.perf_counter_ns()
                processor.force_flush(timeout_millis=120_000)
                exported.append((elapsed + time.perf_counter_ns() - flush_started) / calls)
        if provider is not None:
            provider.shutdown()
        instrument.set_tracer_provider(None)
    plain_ns = statistics.median(plain)
    traced_ns = statistics.median(traced)
    return Result(
        name=scenario.name,
        what=scenario.what,
        plain_ns=round(plain_ns, 1),
        traced_ns=round(traced_ns, 1),
        inline_overhead_ns=round(traced_ns - plain_ns, 1),
        with_export_overhead_ns=round(statistics.median(exported) - plain_ns, 1)
        if exported
        else None,
    )


def cpu() -> str:
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
            )
            return out.stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def machine() -> dict[str, Any]:
    return {
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "os": platform.platform(),
        "cpu": cpu(),
        "agent_trace": version("agent-trace"),
        "opentelemetry_sdk": version("opentelemetry-sdk"),
    }


def micro(ns: float | None) -> str:
    return "-" if ns is None else f"{ns / 1000:.1f} µs"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--calls", type=int, default=20_000)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--quick", action="store_true", help="500 calls x 3 rounds, a smoke run")
    args = parser.parse_args()
    calls, rounds = (500, 3) if args.quick else (args.calls, args.rounds)

    results = [measure(s, calls, rounds) for s in SCENARIOS]
    info = machine()
    print(f"{info['cpu']}, {info['os']}, Python {info['python']}")
    print(f"{calls:,} calls x {rounds} rounds")
    print(f"{'scenario':<36} {'plain':>9} {'traced':>9} {'added':>9} {'with export':>12}")
    for r in results:
        print(
            f"{r.name:<36} {micro(r.plain_ns):>9} {micro(r.traced_ns):>9} "
            f"{micro(r.inline_overhead_ns):>9} {micro(r.with_export_overhead_ns):>12}"
        )
    major, minor = sys.version_info[:2]
    name = "overhead-sample.json" if args.quick else f"overhead-py{major}.{minor}.json"
    out = RESULTS / name
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(r) for r in results]
    payload = {"machine": info, "calls": calls, "rounds": rounds, "results": rows}
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
