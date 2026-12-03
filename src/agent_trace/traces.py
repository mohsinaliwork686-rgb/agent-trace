"""Reading a trace file back into traces: span trees with totals.

The rules here are the same as the viewer's (viewer/model.js), and a test checks the two agree on
the example traces:

- a span's **category** comes from ``gen_ai.operation.name``: model call, tool, run, retrieval,
  embeddings, or other;
- **tokens, cost and model calls** are summed over inference spans that have no inference span
  above them. A nested one, such as the Anthropic SDK's own span inside a ``@traced_llm`` span, is
  the same call seen from a lower layer and is not counted again;
- a span is a **retry** when its ``agent_trace.attempt`` is above 1 and the sibling before it with
  the same name failed;
- the same span delivered twice (same trace and span id) is kept once.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from agent_trace import attributes as attr
from agent_trace.otlp_json import KIND_NAMES, STATUS_NAMES, attribute_dict, read_lines

Category = Literal["run", "llm", "tool", "retrieval", "embeddings", "other"]

_CATEGORIES: dict[str, Category] = {
    attr.OP_INVOKE_AGENT: "run",
    attr.OP_INVOKE_WORKFLOW: "run",
    attr.OP_EXECUTE_TOOL: "tool",
    attr.OP_RETRIEVAL: "retrieval",
    attr.OP_EMBEDDINGS: "embeddings",
    **{op: "llm" for op in attr.INFERENCE_OPERATIONS},
}


@dataclass
class Event:
    name: str
    time_ns: int
    attributes: dict[str, Any]


@dataclass
class SpanNode:
    trace_id: str
    span_id: str
    parent_id: str
    name: str
    kind: str
    start_ns: int
    end_ns: int
    attributes: dict[str, Any]
    events: list[Event]
    status: str
    status_message: str | None
    service: str | None
    scope: str
    children: list[SpanNode] = field(default_factory=list)
    depth: int = 0
    retry: bool = False
    #: True for an inference span with no inference span above it: the one whose tokens count.
    counted: bool = False

    @property
    def duration_ms(self) -> float:
        return max(0, self.end_ns - self.start_ns) / 1e6

    @property
    def operation(self) -> str | None:
        value = self.attributes.get(attr.GEN_AI_OPERATION_NAME)
        return value if isinstance(value, str) else None

    @property
    def category(self) -> Category:
        return _CATEGORIES.get(self.operation or "", "other")

    @property
    def is_error(self) -> bool:
        return self.status == "error"

    def number(self, name: str) -> float | None:
        value = self.attributes.get(name)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return value
        return None


@dataclass
class Totals:
    duration_ms: float = 0.0
    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    unpriced_calls: int = 0
    errors: int = 0
    retries: int = 0


@dataclass
class Trace:
    trace_id: str
    spans: list[SpanNode]
    roots: list[SpanNode]
    totals: Totals

    @property
    def start_ns(self) -> int:
        return min(s.start_ns for s in self.spans)

    @property
    def end_ns(self) -> int:
        return max(s.end_ns for s in self.spans)

    @property
    def name(self) -> str:
        return self.roots[0].name if self.roots else self.trace_id

    def walk(self) -> Iterable[SpanNode]:
        """Every span, depth first, children in the order they started."""
        stack = list(reversed(self.roots))
        while stack:
            node = stack.pop()
            yield node
            stack.extend(reversed(node.children))


def load(path: str | Path) -> list[Trace]:
    return parse(Path(path).read_text(encoding="utf-8"))


def parse(text: str) -> list[Trace]:
    """Every trace in a file of OTLP/JSON (lines or one document), oldest first."""
    seen: dict[tuple[str, str], SpanNode] = {}
    for data in read_lines(text):
        for resource_spans in data.resource_spans:
            resource = attribute_dict(resource_spans.resource.attributes)
            service = resource.get("service.name")
            for scope_spans in resource_spans.scope_spans:
                for span in scope_spans.spans:
                    node = SpanNode(
                        trace_id=span.trace_id,
                        span_id=span.span_id,
                        parent_id=span.parent_span_id or "",
                        name=span.name,
                        kind=KIND_NAMES.get(span.kind, "unspecified"),
                        start_ns=int(span.start_time_unix_nano),
                        end_ns=int(span.end_time_unix_nano),
                        attributes=attribute_dict(span.attributes),
                        events=[
                            Event(e.name, int(e.time_unix_nano), attribute_dict(e.attributes))
                            for e in span.events
                        ],
                        status=STATUS_NAMES.get(span.status.code, "unset"),
                        status_message=span.status.message,
                        service=service if isinstance(service, str) else None,
                        scope=scope_spans.scope.name,
                    )
                    seen.setdefault((node.trace_id, node.span_id), node)
    by_trace: dict[str, list[SpanNode]] = {}
    for node in seen.values():
        by_trace.setdefault(node.trace_id, []).append(node)
    traces = [_build(trace_id, nodes) for trace_id, nodes in by_trace.items()]
    return sorted(traces, key=lambda t: t.start_ns)


def _build(trace_id: str, nodes: list[SpanNode]) -> Trace:
    ids = {node.span_id: node for node in nodes}
    roots = []
    for node in sorted(nodes, key=lambda n: n.start_ns):
        parent = ids.get(node.parent_id)
        if parent is None:
            roots.append(node)
        else:
            parent.children.append(node)
    trace = Trace(trace_id=trace_id, spans=nodes, roots=roots, totals=Totals())
    _mark(roots, depth=0, inside_inference=False)
    trace.totals = _totals(trace)
    return trace


def _mark(nodes: list[SpanNode], depth: int, inside_inference: bool) -> None:
    previous: dict[str, SpanNode] = {}
    for node in nodes:
        node.depth = depth
        is_inference = node.category == "llm"
        node.counted = is_inference and not inside_inference
        attempt = node.number(attr.ATTEMPT)
        before = previous.get(node.name)
        node.retry = attempt is not None and attempt > 1 and before is not None and before.is_error
        previous[node.name] = node
        _mark(node.children, depth + 1, inside_inference or is_inference)


def _totals(trace: Trace) -> Totals:
    totals = Totals(duration_ms=(trace.end_ns - trace.start_ns) / 1e6)
    cost = 0.0
    priced = 0
    for node in trace.spans:
        if node.is_error:
            totals.errors += 1
        if node.retry:
            totals.retries += 1
        if node.category == "tool":
            totals.tool_calls += 1
        if not node.counted:
            continue
        totals.llm_calls += 1
        inputs = node.number(attr.GEN_AI_USAGE_INPUT_TOKENS)
        outputs = node.number(attr.GEN_AI_USAGE_OUTPUT_TOKENS)
        totals.input_tokens += int(inputs or 0)
        totals.output_tokens += int(outputs or 0)
        dollars = node.number(attr.COST_USD)
        if dollars is not None:
            cost += dollars
            priced += 1
        elif inputs is not None or outputs is not None:
            totals.unpriced_calls += 1
    totals.cost_usd = cost if priced else None
    return totals
