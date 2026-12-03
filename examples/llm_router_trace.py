"""llm-router's fallback chain, traced from outside, with no change to llm-router.

llm-router (github.com/mohsinaliwork686-rgb/llm-router) sends a request down a list of models
until one answers, retrying the ones that might recover and skipping the ones that won't, under a
hard daily spending cap. Its ``Router`` takes a mapping of provider adapters, so this example wraps
each adapter's ``complete`` in ``@traced_llm`` and the router's own ``complete`` in a workflow run.

It runs llm-router's demo configuration on its simulated providers (no key, no network): the
"resilient" policy tries ``frontier`` (down, 503, retried once), then ``backup`` (key revoked, 401,
skipped), then ``budget``, which answers. Then one request to the "best" policy with the daily cap
nearly spent, which the router refuses before calling any model.

    pip install -e ../llm-router          # or from github.com/mohsinaliwork686-rgb/llm-router
    python examples/llm_router_trace.py   # writes examples/traces/llm-router.jsonl
    agent-trace show examples/traces/llm-router.jsonl

The prices are the demo config's own made-up ones, passed to agent-trace so each attempt has a cost.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from llm_router.core.budget import BudgetGuard
from llm_router.core.chat import ChatMessage, ChatRequest, Completion
from llm_router.core.config import ModelConfig, RouterConfig, parse_config
from llm_router.core.providers import Provider, build_providers
from llm_router.core.router import Attempt, Router, RoutingFailed
from llm_router.core.spend import MemorySpendStore
from opentelemetry.trace import Span

from agent_trace import LLMRequest, ModelPrice, traced_llm, traced_run
from agent_trace.export import configure

TRACE = Path(__file__).resolve().parent / "traces" / "llm-router.jsonl"

# llm-router's examples/demo.yaml, with the in-memory spend store instead of Redis.
DEMO: dict[str, Any] = {
    "providers": {
        "outage": {"type": "simulated", "fail_with": 503},
        "revoked": {"type": "simulated", "fail_with": 401},
        "steady": {
            "type": "simulated",
            "latency_ms": 300,
            "reply": "Hello! This answer came from a simulated model.",
        },
    },
    "models": {
        "frontier": {
            "provider": "outage",
            "model": "sim-frontier",
            "input_per_million": 15,
            "output_per_million": 75,
            "max_output_tokens": 4000,
        },
        "backup": {
            "provider": "revoked",
            "model": "sim-backup",
            "input_per_million": 3,
            "output_per_million": 15,
            "max_output_tokens": 4000,
        },
        "premium": {
            "provider": "steady",
            "model": "sim-premium",
            "input_per_million": 15,
            "output_per_million": 75,
            "max_output_tokens": 4000,
        },
        "budget": {
            "provider": "steady",
            "model": "sim-budget",
            "input_per_million": 0.5,
            "output_per_million": 1.5,
            "max_output_tokens": 4000,
        },
    },
    "policies": {"resilient": ["frontier", "backup", "budget"], "best": ["premium", "budget"]},
    "default_policy": "resilient",
    "budget": {"daily_usd": 1.00, "on_exceeded": "reject"},
    "store": {"type": "memory"},
    "retry": {"attempts_per_model": 2, "backoff_ms": 100, "timeout_seconds": 10},
}


def read_request(arguments: Mapping[str, Any]) -> LLMRequest:
    """llm-router's adapters take (model, request, max_tokens) in its own shapes."""
    model: ModelConfig = arguments["model"]
    request: ChatRequest = arguments["request"]
    return LLMRequest(
        model=model.model,
        max_tokens=arguments["max_tokens"],
        temperature=request.temperature,
        messages=[{"role": m.role, "content": m.content} for m in request.messages],
    )


class TracedProvider:
    """An llm-router provider adapter whose every call is a model-call span."""

    def __init__(self, inner: Provider) -> None:
        self.inner = inner

    @traced_llm(provider="llm-router.simulated", request=read_request)
    async def complete(
        self, model: ModelConfig, request: ChatRequest, max_tokens: int
    ) -> Completion:
        return await self.inner.complete(model, request, max_tokens)

    async def close(self) -> None:
        await self.inner.close()


async def spend(guard: BudgetGuard, micros: int) -> None:
    reservation = await guard.reserve(micros)
    await guard.settle(reservation, micros)


def prices(config: RouterConfig) -> dict[str, ModelPrice]:
    return {
        m.model: ModelPrice(input=m.input_per_million, output=m.output_per_million)
        for m in config.models.values()
    }


def note_refusals(span: Span, attempts: tuple[Attempt, ...]) -> None:
    """The cap refuses a model before any call, so no model-call span shows it: an event does."""
    for attempt in attempts:
        if attempt.outcome == "over_budget":
            span.add_event(
                "llm_router.over_budget",
                {"llm_router.model": attempt.model, "llm_router.detail": attempt.detail},
            )


async def ask(router: Router, policy: str, question: str, max_tokens: int | None = None) -> str:
    request = ChatRequest(messages=(ChatMessage("user", question),), max_tokens=max_tokens)
    run = traced_run(f"llm-router {policy}", kind="workflow", description=f"policy {policy}")
    try:
        with run as span:
            try:
                routed = await router.complete(policy, request)
            except RoutingFailed as refused:
                note_refusals(span, refused.attempts)
                raise  # the run records it as an error: llm-router answers this with HTTP 429
            note_refusals(span, routed.attempts)
            span.set_attribute("llm_router.model", routed.model.name)
    except RoutingFailed as refused:
        return f"refused: {refused}"
    tried = ", ".join(f"{a.model} {a.outcome}" for a in routed.attempts)
    return f"{routed.completion.text!r} from {routed.model.name} after: {tried}"


async def run() -> None:
    config = parse_config(DEMO)
    store = MemorySpendStore()
    guard = BudgetGuard(config.budget, config.clients, store)
    providers = {name: TracedProvider(p) for name, p in build_providers(config, {}).items()}
    router = Router(config, providers, guard)
    print("resilient:", await ask(router, "resilient", "Say hello in one short sentence."))
    # Spend all but $0.01 of the $1.00 cap. Up to 4,000 tokens at $75 a million (premium's worst
    # case, about $0.30) no longer fits, so the router skips premium and the cheap model answers.
    await spend(guard, 990_000)
    print("best:     ", await ask(router, "best", "Write me a long story.", max_tokens=4000))
    # Spend $0.009 more: under a tenth of a cent is left, below even the cheap model's worst case
    # (4,000 tokens at $1.50 a million), so the request is refused before any call.
    await spend(guard, 9_000)
    print("best:     ", await ask(router, "best", "Write me a long story.", max_tokens=4000))
    for provider in providers.values():
        await provider.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=TRACE)
    args = parser.parse_args()
    args.out.unlink(missing_ok=True)
    tracing = configure(
        service_name="llm-router", json_path=args.out, prices=prices(parse_config(DEMO))
    )
    asyncio.run(run())
    tracing.shutdown()
    print(f"trace written to {args.out}")


if __name__ == "__main__":
    main()
