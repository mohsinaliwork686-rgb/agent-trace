"""Reading trace files back: trees, totals that count each call once, the CLI and the page."""

from __future__ import annotations

import contextlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

from agent_trace import cli
from agent_trace.instrument import traced_llm, traced_run, traced_tool
from agent_trace.otlp_json import encode
from agent_trace.page import render
from agent_trace.testing import CapturedSpans, capture_spans
from agent_trace.traces import parse
from helpers import message, message_json, sdk_client


class Busy(Exception):
    status_code = 529


def run_with_retry_and_sdk_spans(spans: CapturedSpans) -> None:
    """A run where the first model call fails, the retry goes through the real SDK with its own
    tracing on (so an SDK span nests inside agent-trace's), and a tool fails."""
    body = message_json(input_tokens=1000, output_tokens=100)
    client = sdk_client(lambda _: (200, body), open_telemetry={"tracer_provider": spans.provider})
    attempts = [Busy("overloaded")]

    @traced_llm(provider="anthropic")
    def ask(model: str = "claude-opus-5-5") -> Any:
        if attempts:
            raise attempts.pop()
        return client.messages.create(
            model=model, max_tokens=64, messages=[{"role": "user", "content": "hi"}]
        )

    @traced_tool
    def lookup(order_id: str) -> None:
        raise KeyError(order_id)

    with traced_run("support agent"):
        for _ in range(2):
            try:
                ask()
                break
            except Busy:
                pass
        with contextlib.suppress(KeyError):
            lookup("QB-9")


def trace_text() -> str:
    with capture_spans() as spans:
        run_with_retry_and_sdk_spans(spans)
    return encode(spans.spans).to_json()


def test_a_file_reads_back_into_one_tree_per_trace() -> None:
    [trace] = parse(trace_text())
    assert trace.name == "invoke_agent support agent"
    [root] = trace.roots
    assert [c.name for c in root.children] == [
        "chat claude-opus-5-5",
        "chat claude-opus-5-5",
        "execute_tool lookup",
    ]
    retry = root.children[1]
    assert [c.name for c in retry.children] == ["anthropic.messages.create"]
    assert [n.depth for n in trace.walk()] == [0, 1, 1, 2, 1]


def test_totals_count_a_call_seen_twice_only_once() -> None:
    [trace] = parse(trace_text())
    t = trace.totals
    assert t.llm_calls == 2  # the failed attempt and the retry; not the SDK's nested span
    assert t.input_tokens == 1000 and t.output_tokens == 100
    assert t.cost_usd == pytest.approx(0.006)  # 1,000 x $4 + 100 x $20, per million: once
    assert t.tool_calls == 1
    assert t.errors == 2
    assert t.retries == 1
    sdk = next(s for s in trace.spans if s.name == "anthropic.messages.create")
    assert sdk.category == "llm" and not sdk.counted


def test_the_same_span_delivered_twice_is_kept_once() -> None:
    line = trace_text()
    [once] = parse(line)
    [twice] = parse(line + "\n" + line + "\n")
    assert len(twice.spans) == len(once.spans)
    assert twice.totals == once.totals


def test_a_span_whose_parent_is_missing_is_a_root() -> None:
    data = json.loads(trace_text())
    spans = data["resourceSpans"][0]["scopeSpans"][0]["spans"]
    data["resourceSpans"][0]["scopeSpans"][0]["spans"] = [
        s for s in spans if s["name"] != "invoke_agent support agent"
    ]
    [trace] = parse(json.dumps(data))
    assert len(trace.roots) == 3


def test_traces_come_back_oldest_first() -> None:
    with capture_spans() as spans:
        with traced_run("first"):
            pass
        with traced_run("second"):
            pass
    names = [t.name for t in parse(encode(spans.spans).to_json())]
    assert names == ["invoke_agent first", "invoke_agent second"]


# ----------------------------------------------------------------------------- the CLI


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "run.jsonl"
    path.write_text(text + "\n", encoding="utf-8")
    return path


def test_show_prints_the_totals_and_the_tree(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["show", str(write(tmp_path, trace_text()))]) == 0
    out = capsys.readouterr().out
    assert "model calls 2 (1 retry)" in out
    assert "tokens 1,000 in / 100 out" in out
    assert "cost $0.0060" in out
    assert "errors 2" in out
    assert re.search(r"├─ chat claude-opus-5-5 .* x 529", out)
    assert re.search(r"chat claude-opus-5-5 .* retry 2 .*1,000 in / 100 out", out)
    assert "(nested, not counted again)" in out
    assert re.search(r"└─ execute_tool lookup .* x KeyError", out)


def test_show_says_when_there_is_nothing(tmp_path: Path) -> None:
    path = write(tmp_path, trace_text())
    assert cli.main(["show", str(path), "--trace", "ffff"]) == 1


def test_prices_prints_the_date_and_the_source(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["prices"]) == 0
    out = capsys.readouterr().out
    assert "as of 2026-12-03" in out
    assert "platform.claude.com/docs/en/about-claude/pricing" in out
    assert re.search(r"claude-opus-5-5 +4 +5 +8 +0.20 +20", out)
    assert "over 100,000 input" in out


# ----------------------------------------------------------------------------- the page


def test_html_writes_one_page_with_everything_inlined(tmp_path: Path) -> None:
    path = write(tmp_path, trace_text())
    out = tmp_path / "page.html"
    assert cli.main(["html", str(path), "-o", str(out)]) == 0
    page = out.read_text(encoding="utf-8")
    assert '<script src="' not in page and 'rel="stylesheet"' not in page
    assert "globalThis.AgentTrace" in page and "--llm:" in page
    data = re.search(r'<script type="application/json" id="trace-data">(.*?)</script>', page)
    assert data is not None
    assert json.loads(data.group(1))["text"] == path.read_text(encoding="utf-8")
    assert "<title>run.jsonl · agent-trace</title>" in page


def test_a_span_name_cant_break_out_of_the_page() -> None:
    hostile = '</script><script>alert("x")</script><!--'
    with capture_spans() as spans, traced_run(hostile):
        message()
    page = render(encode(spans.spans).to_json(), title="<b>trace</b>")
    assert hostile not in page
    assert page.count("</script>") == 3  # the two inlined scripts and the data tag
    assert "<title>&lt;b&gt;trace&lt;/b&gt; · agent-trace</title>" in page
    data = re.search(r'id="trace-data">(.*?)</script>', page)
    assert data is not None
    [trace] = parse(json.loads(data.group(1))["text"])
    assert trace.name == f"invoke_agent {hostile}"


def test_the_shared_expectations_are_what_the_python_reader_gives() -> None:
    """tests/data/expected.json is what the viewer's JavaScript model is tested against; this keeps
    it equal to the Python reader's answer, so the two readers agree."""
    import importlib.util

    root = Path(__file__).parent
    spec = importlib.util.spec_from_file_location("make_expected", root / "data/make_expected.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    committed = json.loads((root / "data/expected.json").read_text(encoding="utf-8"))
    assert module.expected() == committed
