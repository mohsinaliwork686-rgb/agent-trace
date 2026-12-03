"""The live run's script, tested offline: the estimate, the cap, and the check against the SDK.

The agent runs over the recorded responses through the real SDK with the SDK's own spans on, as
the live run has them, so the comparison of agent-trace's spans with the SDK's is exercised for
real. Nothing is sent anywhere.
"""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import live_run
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from agent_trace import instrument
from agent_trace.export import CostingSpanExporter, JsonLinesSpanExporter

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))

import support_agent  # noqa: E402


def recorded_client_with_sdk_spans(provider: TracerProvider) -> anthropic.Anthropic:
    replies = iter(json.loads(support_agent.RECORDED.read_text(encoding="utf-8")))

    def handler(request: httpx2.Request) -> httpx2.Response:
        reply = next(replies)
        return httpx2.Response(reply["status"], json=reply["body"])

    return anthropic.Anthropic(
        api_key="offline-no-key",
        max_retries=0,
        open_telemetry={"tracer_provider": provider},
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )


def test_without_yes_it_prints_an_estimate_and_sends_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(live_run, "TRACE", tmp_path / "live.jsonl")
    monkeypatch.setattr(sys, "argv", ["live_run.py"])

    def no_client(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("no client may be made without --yes")

    monkeypatch.setattr(anthropic, "Anthropic", no_client)
    live_run.main()
    out = capsys.readouterr().out
    assert "3 questions to claude-opus-5-5 at effort medium" in out
    assert "nothing sent" in out
    assert not (tmp_path / "live.jsonl").exists()


def test_the_estimate_is_below_the_worst_case_and_the_worst_case_counts_every_turn() -> None:
    e = live_run.estimate("claude-opus-5-5")
    assert e.calls == 12 and e.worst_calls == 18
    assert Decimal("0.05") < e.usd < e.worst_usd
    with pytest.raises(SystemExit, match="no price"):
        live_run.estimate("claude-unknown")


def test_the_cap_stops_before_a_call_that_could_pass_it() -> None:
    spend = live_run.Spend(model="claude-opus-5-5", cap=Decimal("0.10"))
    with pytest.raises(live_run.OverCap):
        spend.before_call()  # one worst-case call is about $0.19
    roomy = live_run.Spend(model="claude-opus-5-5", cap=Decimal("1.00"))
    roomy.before_call()


def test_agent_trace_and_the_sdk_agree_on_every_calls_tokens(tmp_path: Path) -> None:
    path = tmp_path / "live.jsonl"
    provider = TracerProvider()
    provider.add_span_processor(
        SimpleSpanProcessor(CostingSpanExporter(JsonLinesSpanExporter(path)))
    )
    client = recorded_client_with_sdk_spans(provider)
    spend = live_run.Spend(model="claude-opus-5-5", cap=Decimal("1.00"))
    with instrument.use_tracer_provider(provider):
        for question in support_agent.QUESTIONS:
            support_agent.run_agent(
                client,
                question,
                backoff=0,
                before_call=spend.before_call,
                on_response=spend.on_response,
            )
    provider.shutdown()
    measured = live_run.compare(path)
    # The 529 attempt has no response, so no SDK usage to compare; the five answered calls do.
    assert measured["calls_checked_against_the_sdk"] == 5
    assert measured["calls_whose_tokens_match"] == 5
    assert measured["mismatches"] == []
    assert measured["model_calls"] == 6  # each counted once, not again for the SDK's own span
    assert measured["input_tokens"] == 1342 + 1561 + 1838 + 1330 + 1452
    assert spend.calls == 5
    assert float(spend.spent) == pytest.approx(measured["cost_usd"])


def test_the_accounts_identifiers_are_scrubbed_before_the_trace_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "live.jsonl"
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(JsonLinesSpanExporter(path)))
    replies = iter(json.loads(support_agent.RECORDED.read_text(encoding="utf-8")))

    def handler(request: httpx2.Request) -> httpx2.Response:
        reply = next(replies)
        headers = {
            "request-id": "req_test_1",
            "anthropic-organization-id": "org-test-identifier",
            "anthropic-workspace-id": "wrkspc_test_identifier",
        }
        return httpx2.Response(reply["status"], json=reply["body"], headers=headers)

    client = anthropic.Anthropic(
        api_key="offline-no-key",
        max_retries=0,
        open_telemetry={"tracer_provider": provider},
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    with instrument.use_tracer_provider(provider):
        support_agent.run_agent(client, support_agent.QUESTIONS[1], backoff=0)
    provider.shutdown()
    before = path.read_text(encoding="utf-8")
    assert "org-test-identifier" in before and "wrkspc_test_identifier" in before
    assert live_run.scrub(path) > 0
    after = path.read_text(encoding="utf-8")
    for identifier in ("org-test-identifier", "wrkspc_test_identifier", "req_test_1"):
        assert identifier not in after
    measured = live_run.compare(path)  # scrubbing leaves everything the check reads intact
    assert measured["calls_whose_tokens_match"] == measured["calls_checked_against_the_sdk"] > 0
