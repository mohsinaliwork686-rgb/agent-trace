"""The examples run, offline, and their traces have the shape the README describes.

The llm-router and grounded examples need those projects installed (the CI "examples" job installs
them at pinned commits); without them those tests are skipped.
"""

from __future__ import annotations

import asyncio
import json
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from agent_trace import config, cost
from agent_trace.testing import CapturedSpans, capture_spans

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))


def attrs(span: Any) -> dict[str, Any]:
    return dict(span.attributes or {})


def runs(spans: CapturedSpans) -> list[Any]:
    roots = [s for s in spans.spans if s.parent is None]
    return sorted(roots, key=lambda s: s.start_time or 0)


def test_the_support_agent_retries_uses_tools_and_recovers_from_a_tool_error() -> None:
    import support_agent

    seen: list[Any] = []
    client = support_agent.recorded_client(seen=seen)
    with capture_spans(config.Settings(capture_content=True)) as spans:
        answers = [support_agent.run_agent(client, q, backoff=0) for q in support_agent.QUESTIONS]
    assert answers[0].startswith("Sorry, Dana: helmets can only be returned unworn")
    assert answers[1].startswith("I couldn't find an order numbered QB-7777")

    first, second = runs(spans)
    names = [s.name for s in spans.children(first)]
    assert names == [
        "chat claude-opus-5-5",
        "chat claude-opus-5-5",
        "execute_tool get_order",
        "chat claude-opus-5-5",
        "execute_tool search_policies",
        "chat claude-opus-5-5",
    ]
    overloaded, retry = spans.children(first)[:2]
    assert attrs(overloaded)["error.type"] == "529"
    assert attrs(retry)["agent_trace.attempt"] == 2
    assert attrs(retry)["gen_ai.request.reasoning.level"] == "medium"
    lookup = spans.children(first)[2]
    assert attrs(lookup)["gen_ai.tool.call.id"] == "toolu_recorded_01"
    # Content was on, so the order came back redacted: the email masked, the name (no shape) not.
    result = attrs(lookup)["gen_ai.tool.call.result"]
    assert result["customer"] == {"name": "Dana Price", "email": "[REDACTED:email]"}
    assert attrs(first)["agent_trace.llm.calls"] == 4
    assert attrs(first)["gen_ai.usage.input_tokens"] == 1342 + 1561 + 1838
    failed = spans.children(second)[1]
    assert attrs(failed)["error.type"] == "LookupError"

    # Every request asked for server-side fallbacks and medium effort, as the README says.
    for request in seen:
        body = json.loads(request.content)
        assert body["fallbacks"] == "default"
        assert body["output_config"] == {"effort": "medium"}
        assert "server-side-fallback-2026-07-01" in request.headers["anthropic-beta"]


def test_the_llm_router_example_shows_retries_fallbacks_and_a_refusal() -> None:
    pytest.importorskip("llm_router")
    import llm_router_trace
    from llm_router.core.config import parse_config

    cost.set_prices(llm_router_trace.prices(parse_config(llm_router_trace.DEMO)))
    try:
        with capture_spans() as spans:
            asyncio.run(llm_router_trace.run())
    finally:
        cost.set_prices(None)
    resilient, best, refused = runs(spans)
    calls = spans.children(resilient)
    assert [s.name for s in calls] == [
        "chat sim-frontier",
        "chat sim-frontier",
        "chat sim-backup",
        "chat sim-budget",
    ]
    assert [attrs(s).get("error.type") for s in calls] == ["503", "503", "401", None]
    assert [attrs(s)["agent_trace.attempt"] for s in calls] == [1, 2, 1, 1]
    assert attrs(calls[3])["agent_trace.cost.usd"] > 0
    assert [e.name for e in best.events] == ["llm_router.over_budget"]
    assert attrs(best)["llm_router.model"] == "budget"
    assert spans.children(refused) == []
    assert attrs(refused)["error.type"] == "llm_router.core.router.OverBudget"
    assert len(refused.events) == 3  # premium and budget refused, then the exception


def test_the_grounded_example_answers_refuses_and_answers_extractively() -> None:
    pytest.importorskip("grounded")
    import grounded_trace

    if not grounded_trace.DOCS.is_dir():
        pytest.skip(f"grounded's demo documents are not at {grounded_trace.DOCS}")
    with capture_spans() as spans:
        grounded_trace.run(grounded_trace.DOCS)
    claude, refused, extractive = runs(spans)
    assert [s.name for s in spans.children(claude)] == [
        "embeddings hashing-384",
        "retrieval",
        "chat claude-opus-5-5",
        "verify overlap",
    ]
    chat = spans.children(claude)[2]
    assert attrs(chat)["gen_ai.request.stream"] is True
    assert attrs(chat)["gen_ai.usage.output_tokens"] == 187
    assert attrs(chat)["agent_trace.cost.usd"] == pytest.approx(
        float((1846 * Decimal(4) + 187 * Decimal(20)) / 1_000_000)
    )
    assert attrs(claude)["grounded.sentences.supported"] == 1
    assert attrs(spans.children(claude)[1])["gen_ai.retrieval.top_k"] == 5
    assert [s.name for s in spans.children(refused)] == ["embeddings hashing-384", "retrieval"]
    assert attrs(refused)["grounded.refused.reason"] == "retrieval"
    assert "answer extractive" in [s.name for s in spans.children(extractive)]
