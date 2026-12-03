"""The live run: the support agent against the real Claude API, traced, checked against the SDK.

It runs ``examples/support_agent.py``'s agent, unchanged, on three questions, with a real client.
The Anthropic SDK's own spans stay **on** here, on purpose: each ``@traced_llm`` span then has the
SDK's ``anthropic.messages.create`` span inside it, and the run checks, call by call, that the
tokens agent-trace read from the response equal the tokens the SDK recorded on its own span. It
also writes the trace (``examples/traces/live-run.jsonl``) and its page, so the README can show a
real run.

It costs money, so without ``--yes`` it only prints an estimate. With ``--yes`` it uses whatever
credentials the SDK finds (``ANTHROPIC_API_KEY``, or an ``ant auth login`` profile); it never reads
a key from a file itself. It stops before any call that could take the spend past ``--max-cost``,
counting each call at its worst case (the whole ``max_tokens``) until the real usage is known.

    python eval/live_run.py              # the estimate; nothing is sent
    python eval/live_run.py --yes        # three questions to Claude Opus 5.5; stops at $1.00

Writes results/live-run.json and examples/traces/live-run.jsonl.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

import anthropic  # noqa: E402
import support_agent as agent  # noqa: E402

from agent_trace import cost  # noqa: E402
from agent_trace.export import configure  # noqa: E402
from agent_trace.page import render  # noqa: E402
from agent_trace.traces import load  # noqa: E402

RESULTS = ROOT / "eval" / "results"
TRACE = ROOT / "examples" / "traces" / "live-run.jsonl"

QUESTIONS = [
    *agent.QUESTIONS,
    "Are carbon frames covered by the warranty, and for how long?",
]

# For the estimate only. Claude's newer tokenizer gives about 30% more tokens than four characters
# a token, so three characters a token errs high.
CHARS_PER_TOKEN = 3.0
TOOL_USE_SYSTEM_PROMPT = 286  # tokens Opus 5.5 adds when tools are present (the pricing page)
REQUEST_OVERHEAD = 100
# Guesses, not measurements: medium effort thinking plus a short answer or a tool call, and what a
# turn adds to the next request (the assistant turn and a tool result).
EXPECTED_CALLS_PER_QUESTION = 4
EXPECTED_OUTPUT_TOKENS = 600
TURN_GROWTH_TOKENS = 900
DEFAULT_MAX_COST = Decimal("1.00")


def first_request_tokens(question: str) -> int:
    text = agent.SYSTEM + json.dumps(agent.TOOL_DEFINITIONS) + question
    return round(len(text) / CHARS_PER_TOKEN) + TOOL_USE_SYSTEM_PROMPT + REQUEST_OVERHEAD


@dataclass(frozen=True)
class Estimate:
    calls: int
    input_tokens: int
    output_tokens: int
    usd: Decimal
    worst_calls: int
    worst_usd: Decimal


def dollars(model: str, input_tokens: int, output_tokens: int) -> Decimal:
    priced = cost.cost_of(model, cost.Usage(input_tokens=input_tokens, output_tokens=output_tokens))
    if priced is None:
        raise SystemExit(f"no price for {model}; add it to cost.py from the pricing page first")
    return priced.usd


def estimate(model: str) -> Estimate:
    calls = inputs = outputs = 0
    worst_calls = worst_inputs = worst_outputs = 0
    for question in QUESTIONS:
        first = first_request_tokens(question)
        for turn in range(EXPECTED_CALLS_PER_QUESTION):
            calls += 1
            inputs += first + turn * TURN_GROWTH_TOKENS
            outputs += EXPECTED_OUTPUT_TOKENS
        for turn in range(agent.MAX_TURNS):
            worst_calls += 1
            worst_inputs += first + turn * (agent.MAX_TOKENS + 300)
            worst_outputs += agent.MAX_TOKENS
    return Estimate(
        calls=calls,
        input_tokens=inputs,
        output_tokens=outputs,
        usd=dollars(model, inputs, outputs),
        worst_calls=worst_calls,
        worst_usd=dollars(model, worst_inputs, worst_outputs),
    )


class OverCap(Exception):
    pass


@dataclass
class Spend:
    model: str
    cap: Decimal
    spent: Decimal = Decimal(0)
    calls: int = 0
    responses: list[dict[str, Any]] = field(default_factory=list)

    def worst_next_call(self) -> Decimal:
        # The longest request this agent can send, every output token used.
        longest = first_request_tokens(max(QUESTIONS, key=len)) + agent.MAX_TURNS * (
            agent.MAX_TOKENS + 300
        )
        return dollars(self.model, longest, agent.MAX_TOKENS)

    def before_call(self) -> None:
        if self.spent + self.worst_next_call() > self.cap:
            raise OverCap(f"stopping: ${self.spent:.4f} spent, the next call could pass the cap")

    def on_response(self, response: Any) -> None:
        self.calls += 1
        usage = response.usage
        counted = cost.Usage(
            input_tokens=usage.input_tokens
            + (usage.cache_read_input_tokens or 0)
            + (usage.cache_creation_input_tokens or 0),
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_input_tokens or 0,
            cache_write_tokens=usage.cache_creation_input_tokens or 0,
        )
        priced = cost.cost_of(response.model, counted)
        self.spent += priced.usd if priced is not None else Decimal(0)
        self.responses.append(
            {
                "model": response.model,
                "stop_reason": response.stop_reason,
                "input_tokens": counted.input_tokens,
                "output_tokens": counted.output_tokens,
            }
        )


#: The Anthropic SDK's own spans record these from the API's response headers. They identify the
#: account the run used, so they're replaced before the trace is written anywhere public.
ACCOUNT_ATTRIBUTES = ("anthropic.organization.id", "anthropic.workspace.id", "anthropic.request.id")
REMOVED = "[removed before publishing]"


def scrub(path: Path) -> int:
    """Replace the account's identifiers in an OTLP/JSON lines file. Returns how many."""
    replaced = 0
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        for resource_spans in data.get("resourceSpans", []):
            for scope_spans in resource_spans.get("scopeSpans", []):
                for span in scope_spans.get("spans", []):
                    for attribute in span.get("attributes", []):
                        if attribute["key"] in ACCOUNT_ATTRIBUTES:
                            attribute["value"] = {"stringValue": REMOVED}
                            replaced += 1
        lines.append(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return replaced


def compare(path: Path) -> dict[str, Any]:
    """For each agent-trace model-call span, the SDK's own span inside it: do the tokens match?"""
    checked = matched = 0
    mismatches = []
    traces = load(path)
    for trace in traces:
        for node in trace.walk():
            if node.category != "llm" or not node.counted:
                continue
            inner = [c for c in node.children if c.name == "anthropic.messages.create"]
            if not inner or inner[0].attributes.get("gen_ai.usage.output_tokens") is None:
                continue  # no SDK span, or a failed call with no usage to compare
            checked += 1
            ours = (
                node.attributes.get("gen_ai.usage.input_tokens"),
                node.attributes.get("gen_ai.usage.output_tokens"),
            )
            theirs = (
                inner[0].attributes.get("gen_ai.usage.input_tokens"),
                inner[0].attributes.get("gen_ai.usage.output_tokens"),
            )
            if ours == theirs:
                matched += 1
            else:
                mismatches.append({"span": node.span_id, "agent_trace": ours, "sdk": theirs})
    totals = [t.totals for t in traces]
    return {
        "traces": len(traces),
        "model_calls": sum(t.llm_calls for t in totals),
        "input_tokens": sum(t.input_tokens for t in totals),
        "output_tokens": sum(t.output_tokens for t in totals),
        "cost_usd": round(sum(t.cost_usd or 0 for t in totals), 6),
        "errors": sum(t.errors for t in totals),
        "retries": sum(t.retries for t in totals),
        "calls_checked_against_the_sdk": checked,
        "calls_whose_tokens_match": matched,
        "mismatches": mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--yes", action="store_true", help="send the requests (costs money)")
    parser.add_argument("--model", default=agent.MODEL)
    parser.add_argument("--effort", default=agent.EFFORT)
    parser.add_argument("--max-cost", type=Decimal, default=DEFAULT_MAX_COST)
    args = parser.parse_args()

    e = estimate(args.model)
    print(f"{len(QUESTIONS)} questions to {args.model} at effort {args.effort}")
    print(
        f"estimate: about {e.calls} calls, {e.input_tokens:,} input and {e.output_tokens:,} output "
        f"tokens, about ${e.usd:.2f}"
    )
    print(
        f"worst case: {e.worst_calls} calls each using all {agent.MAX_TOKENS:,} output tokens, "
        f"${e.worst_usd:.2f}; the run stops before any call that could pass ${args.max_cost:.2f}"
    )
    if not args.yes:
        print("nothing sent. Add --yes to run it.")
        return

    TRACE.unlink(missing_ok=True)
    tracing = configure(service_name="support-agent-live", json_path=TRACE)
    # The SDK's own spans stay on (they go to the provider configure() registered), and its own
    # retries stay off, so every attempt is a span of the agent's.
    client = anthropic.Anthropic(max_retries=0)
    spend = Spend(model=args.model, cap=args.max_cost)
    answers = []
    stopped = None
    try:
        for question in QUESTIONS:
            reply = agent.run_agent(
                client,
                question,
                model=args.model,
                effort=args.effort,
                before_call=spend.before_call,
                on_response=spend.on_response,
            )
            answers.append({"question": question, "answer": reply})
            print(f"Q: {question}\nA: {reply}\n")
    except OverCap as error:
        stopped = str(error)
        print(stopped)
    finally:
        tracing.shutdown()

    removed = scrub(TRACE)
    print(f"replaced {removed} account identifiers the SDK recorded on its own spans")
    measured = compare(TRACE)
    TRACE.with_suffix(".html").write_text(
        render(TRACE.read_text(encoding="utf-8"), title=TRACE.name), encoding="utf-8"
    )
    report = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": args.model,
        "effort": args.effort,
        "estimate_usd": float(e.usd),
        "spent_usd_from_responses": float(spend.spent),
        "stopped": stopped,
        "trace": measured,
        "answers": answers,
        "responses": spend.responses,
    }
    out = RESULTS / "live-run.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"{measured['model_calls']} model calls, ${measured['cost_usd']:.4f} by agent-trace's "
        f"count; tokens matched the SDK's own span on {measured['calls_whose_tokens_match']} of "
        f"{measured['calls_checked_against_the_sdk']} calls"
    )
    print(f"wrote {out}, {TRACE} and {TRACE.with_suffix('.html')}")
    # The viewer's tests read every trace in examples/traces/; give them the new one's answers.
    subprocess.run([sys.executable, str(ROOT / "tests" / "data" / "make_expected.py")], check=True)


if __name__ == "__main__":
    main()
