"""A small support agent for Quillbrook Cycles, traced with agent-trace.

The agent is the usual loop: ask Claude with two tools, run the tool it asks for, send the result
back, repeat until it answers. It calls the real Anthropic SDK. By default it runs **offline**: the
SDK talks to a mock transport that plays back responses written by hand in the documented Messages
API shape (examples/recorded/support-agent.json), so no key and no network are needed, and the
first call is answered with a 529 "overloaded" on purpose, to show a retry.

    python examples/support_agent.py                   # offline, to examples/traces/
    python examples/support_agent.py --capture-content # prompts and tool data too, redacted
    agent-trace show examples/traces/support-agent.jsonl

``eval/live_run.py`` runs this same agent against the real API (it needs a key and costs money).

Choices, and why:

- Claude Opus 5.5 at effort ``medium`` (set explicitly: it is also the default), with
  server-side fallbacks on, as Anthropic's guidance for Opus 5.5 advises; a ``refusal`` stop
  reason ends the run.
- The SDK's own retries are off (``max_retries=0``) and the agent retries 429, 5xx and 529 itself,
  so every attempt is its own span. The SDK's own spans are off too (``open_telemetry=False``):
  ``@traced_llm`` is the inference span here, and with both on every call would appear twice.
- Each tool call is wrapped in ``tool_call_id`` so its span carries Claude's ``toolu_`` id.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import anthropic
import httpx2
from anthropic.types.beta import (
    BetaMessageParam,
    BetaOutputConfigParam,
    BetaToolParam,
    BetaToolResultBlockParam,
)

import agent_trace
from agent_trace import tool_call_id, traced_llm, traced_run, traced_tool
from agent_trace.export import configure

HERE = Path(__file__).resolve().parent
RECORDED = HERE / "recorded" / "support-agent.json"
TRACE = HERE / "traces" / "support-agent.jsonl"

MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOKENS = 4096
MAX_TURNS = 6
MAX_ATTEMPTS = 3
RETRYABLE = {408, 409, 429, 500, 502, 503, 504, 529}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

QUESTIONS = [
    "Hi, it's Dana. Can I return the helmet from order QB-1042? I've worn it once.",
    "Where is my order QB-7777?",
]

SYSTEM = (
    "You are the support assistant for Quillbrook Cycles, a bike shop at 14 Mill Lane, Ashworth. "
    "Answer from the shop's policies and the customer's orders only: look them up with the tools "
    "before you answer, and say so plainly when something isn't covered. Be brief and kind."
)

# ----------------------------------------------------------------------------- the tools

POLICIES = [
    {
        "id": "returns-1",
        "title": "Returns",
        "text": "Unworn items in their original packaging can be returned within 30 days of "
        "delivery for a full refund. Bikes can be returned if ridden less than 50 km.",
    },
    {
        "id": "returns-2",
        "title": "Helmets",
        "text": "For safety, helmets can only be returned unworn and in their original packaging. "
        "A worn helmet can't be resold, so it can't be refunded unless it is faulty.",
    },
    {
        "id": "warranty-1",
        "title": "Warranty",
        "text": "Accessories are covered against manufacturing defects for 2 years. Carbon frames "
        "are covered for 5 years.",
    },
]

ORDERS = {
    "QB-1042": {
        "order": "QB-1042",
        "customer": {"name": "Dana Price", "email": "dana.price@quillbrook.example"},
        "items": [{"sku": "HLM-AERO-M", "name": "Aero road helmet, medium", "price": "89.00"}],
        "status": "delivered",
        "delivered": "2026-11-24",
    }
}


@traced_tool(description="Look up a customer's order by its number, such as QB-1042")
def get_order(order_id: str) -> dict[str, Any]:
    if order_id not in ORDERS:
        raise LookupError(f"no order {order_id}")
    return ORDERS[order_id]


@traced_tool(description="Search Quillbrook's support policies")
def search_policies(query: str) -> list[dict[str, str]]:
    words = {w for w in query.lower().split() if len(w) > 3}
    scored = [(len(words & set(p["text"].lower().split())), p) for p in POLICIES]
    return [p for score, p in sorted(scored, key=lambda s: -s[0]) if score][:2]


TOOLS: dict[str, Callable[..., Any]] = {"get_order": get_order, "search_policies": search_policies}

TOOL_DEFINITIONS: list[BetaToolParam] = [
    {
        "name": "get_order",
        "description": "Look up a customer's order by its number, such as QB-1042.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "The order number."}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_policies",
        "description": "Search the shop's policies on returns, warranty and delivery.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to look for."}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]

# ----------------------------------------------------------------------------- the agent


@traced_llm(provider="anthropic")
def ask_claude(
    client: anthropic.Anthropic,
    *,
    model: str,
    max_tokens: int,
    system: str,
    messages: list[BetaMessageParam],
    tools: list[BetaToolParam],
    output_config: BetaOutputConfigParam,
) -> Any:
    return client.beta.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
        tools=tools,
        output_config=output_config,
        betas=[FALLBACK_BETA],
        fallbacks="default",
    )


def ask_with_retries(client: anthropic.Anthropic, backoff: float, **request: Any) -> Any:
    """Each attempt is one ``ask_claude`` call, so one span; a 529 then shows as a retry."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return ask_claude(client, **request)
        except anthropic.APIStatusError as error:
            if error.status_code not in RETRYABLE or attempt == MAX_ATTEMPTS:
                raise
            wait = error.response.headers.get("retry-after")
            time.sleep(float(wait) if wait else backoff * 2 ** (attempt - 1))
    raise AssertionError("unreachable")


def text_of(response: Any) -> str:
    return "".join(block.text for block in response.content if block.type == "text").strip()


def run_agent(
    client: anthropic.Anthropic,
    question: str,
    *,
    model: str = MODEL,
    effort: str = EFFORT,
    backoff: float = 1.0,
    before_call: Callable[[], None] | None = None,
    on_response: Callable[[Any], None] | None = None,
) -> str:
    """Answer one question. ``before_call`` runs before each model request (eval/live_run.py
    stops there when the spend cap is near); ``on_response`` sees each response."""
    with traced_run("support agent", description="Answers Quillbrook Cycles' customers"):
        messages: list[BetaMessageParam] = [{"role": "user", "content": question}]
        for _ in range(MAX_TURNS):
            if before_call is not None:
                before_call()
            response = ask_with_retries(
                client,
                backoff,
                model=model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                output_config={"effort": effort},
            )
            if on_response is not None:
                on_response(response)
            if response.stop_reason == "refusal":
                return "Sorry, I can't help with that one. A person from the shop will reply."
            # The whole content goes back, thinking blocks included, unchanged.
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason != "tool_use":
                answer = text_of(response)
                if response.stop_reason == "max_tokens":
                    answer += " [cut off]"
                return answer
            results: list[BetaToolResultBlockParam] = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                with tool_call_id(block.id):
                    try:
                        output = TOOLS[block.name](**block.input)
                        content, failed = json.dumps(output), False
                    except Exception as error:  # the model gets the error and can recover
                        content, failed = f"error: {error}", True
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": content,
                        "is_error": failed,
                    }
                )
            messages.append({"role": "user", "content": results})
        return "Stopped after too many steps."


# ----------------------------------------------------------------------------- offline


def recorded_client(
    path: Path = RECORDED, seen: list[httpx2.Request] | None = None
) -> anthropic.Anthropic:
    """The real SDK over a transport that plays back the hand-written responses in order."""
    script: Iterator[dict[str, Any]] = iter(json.loads(path.read_text(encoding="utf-8")))

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        assert body["model"] and body["tools"] and body["messages"], "a malformed request"
        if seen is not None:
            seen.append(request)
        reply = next(script)
        return httpx2.Response(
            reply["status"], json=reply["body"], headers={"request-id": "req_recorded"}
        )

    return anthropic.Anthropic(
        api_key="offline-no-key",
        max_retries=0,
        open_telemetry=False,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=TRACE)
    parser.add_argument("--capture-content", action="store_true", help="record content, redacted")
    args = parser.parse_args()

    args.out.unlink(missing_ok=True)
    tracing = configure(
        service_name="support-agent",
        json_path=args.out,
        capture_content=args.capture_content,
    )
    client = recorded_client()
    for question in QUESTIONS:
        print(f"Q: {question}\nA: {run_agent(client, question, backoff=0.05)}\n")
    tracing.shutdown()
    print(f"trace written to {args.out} (agent-trace {agent_trace.__version__})")


if __name__ == "__main__":
    main()
