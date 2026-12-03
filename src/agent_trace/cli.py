"""``agent-trace show``, ``html`` and ``prices``. Reads arguments; the work is elsewhere."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from agent_trace import attributes as attr
from agent_trace import cost
from agent_trace.page import render
from agent_trace.traces import SpanNode, Trace, load


def money(value: float | None) -> str:
    if value is None:
        return "no price"
    if value == 0:
        return "$0"
    if value < 0.0001:
        return "<$0.0001"
    return f"${value:.4f}" if value < 1 else f"${value:,.2f}"


def seconds(ms: float) -> str:
    return f"{ms / 1000:.2f} s" if ms >= 100 else f"{ms:.1f} ms"


def summary(trace: Trace) -> list[str]:
    t = trace.totals
    started = datetime.fromtimestamp(trace.start_ns / 1e9, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    service = next((s.service for s in trace.spans if s.service), None)
    head = f"trace {trace.trace_id[:12]}  {service or ''}  {started}  {seconds(t.duration_ms)}"
    retries = f" ({t.retries} retr{'y' if t.retries == 1 else 'ies'})" if t.retries else ""
    unpriced = ""
    if t.unpriced_calls and t.cost_usd is not None:
        unpriced = f" + {t.unpriced_calls} unpriced"
    parts = [
        f"model calls {t.llm_calls}{retries}",
        f"tool calls {t.tool_calls}",
        f"tokens {t.input_tokens:,} in / {t.output_tokens:,} out",
        f"cost {money(t.cost_usd)}{unpriced}",
        f"errors {t.errors}",
    ]
    return [head, "  " + "   ".join(parts)]


def describe(node: SpanNode) -> str:
    notes = []
    if node.retry:
        notes.append(f"retry {int(node.number(attr.ATTEMPT) or 0)}")
    if node.is_error:
        notes.append(f"x {node.attributes.get(attr.ERROR_TYPE, 'error')}")
    if node.category == "llm":
        inputs = node.number(attr.GEN_AI_USAGE_INPUT_TOKENS)
        outputs = node.number(attr.GEN_AI_USAGE_OUTPUT_TOKENS)
        if inputs is not None or outputs is not None:
            notes.append(f"{int(inputs or 0):,} in / {int(outputs or 0):,} out")
        dollars = node.number(attr.COST_USD)
        if dollars is not None:
            notes.append(money(dollars))
        if not node.counted:
            notes.append("(nested, not counted again)")
    elif node.category == "run":
        dollars = node.number(attr.COST_USD)
        if dollars is not None:
            notes.append(money(dollars))
    return "  ".join(notes)


def tree(trace: Trace) -> list[str]:
    lines: list[str] = []

    def visit(node: SpanNode, prefix: str, last: bool, top: bool) -> None:
        branch = "" if top else ("└─ " if last else "├─ ")
        label = f"{prefix}{branch}{node.name}"
        lines.append(f"{label:<58} {seconds(node.duration_ms):>9}  {describe(node)}".rstrip())
        child_prefix = prefix if top else prefix + ("   " if last else "│  ")
        for i, child in enumerate(node.children):
            visit(child, child_prefix, i == len(node.children) - 1, False)

    for root in trace.roots:
        visit(root, "", True, True)
    return lines


def show(path: Path, trace_id: str | None) -> int:
    traces = load(path)
    if trace_id:
        traces = [t for t in traces if t.trace_id.startswith(trace_id)]
    if not traces:
        print("no traces found", file=sys.stderr)
        return 1
    for i, trace in enumerate(traces):
        if i:
            print()
        print("\n".join(summary(trace)))
        print()
        print("\n".join(tree(trace)))
    return 0


def prices() -> int:
    print(f"Claude prices on the Claude API, USD per million tokens, as of {cost.PRICES_AS_OF}")
    print(f"source: {cost.PRICES_SOURCE}")
    print()
    widths = (20, 7, 9, 9, 11, 7)
    header = ("model", "input", "5m write", "1h write", "cache read", "output")

    def line(cells: Sequence[object]) -> str:
        first, *rest = ("-" if c is None else str(c) for c in cells)
        return f"{first:<{widths[0]}} " + " ".join(
            f"{c:>{w}}" for c, w in zip(rest, widths[1:], strict=True)
        )

    print(line(header))
    for name, price in cost.current_table().items():
        rates = (price.input, price.cache_write_5m, price.cache_write_1h, price.cache_read)
        print(line((name, *rates, price.output)))
        long, above = price.long_context, price.long_context_above
        if long is not None and above is not None:
            rates = (long.input, long.cache_write_5m, long.cache_write_1h, long.cache_read)
            print(line((f"  over {above:,} input", *rates, long.output)))
    return 0


def html(path: Path, out: Path | None) -> int:
    text = path.read_text(encoding="utf-8")
    load(path)  # fail here, with a clear error, rather than in the browser
    target = out or path.with_suffix(".html")
    target.write_text(render(text, title=path.name), encoding="utf-8")
    print(f"wrote {target}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-trace", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    show_cmd = commands.add_parser("show", help="print each trace in a file as a tree with totals")
    show_cmd.add_argument("file", type=Path)
    show_cmd.add_argument("--trace", help="only traces whose id starts with this")
    html_cmd = commands.add_parser("html", help="write one self-contained viewer page for a file")
    html_cmd.add_argument("file", type=Path)
    html_cmd.add_argument("-o", "--out", type=Path, help="default: the file with .html")
    commands.add_parser("prices", help="print the price table, its date and its source")
    args = parser.parse_args(argv)

    if args.command == "show":
        return show(args.file, args.trace)
    if args.command == "html":
        return html(args.file, args.out)
    return prices()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
