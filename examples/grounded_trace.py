"""grounded's question pipeline, traced from outside, with no change to grounded.

grounded (github.com/mohsinaliwork686-rgb/grounded) answers questions from documents: it retrieves
passages, refuses before any model call when none is close enough, lets Claude answer with native
citations, and checks every sentence against the passage it cites. Its ``ask_events`` takes its
parts as a ``Components`` bundle, so this example wraps each part:

- the embedder's ``encode`` as an embeddings step;
- the store's ``search`` as ``@traced_retrieval`` (top k, how many came back);
- the answer model's ``stream`` as ``@traced_llm``: a generator, so its span lasts until the last
  piece of the answer;
- the sentence checker's ``predict`` as a step.

It runs offline on grounded's own stand-ins (in-memory store, hashing embedder, word-overlap
checker) and its demo documents, and asks three questions:

1. one answered by grounded's real ``ClaudeAnswerer`` through the real Anthropic SDK, over a mock
   transport that streams back a response written by hand in the documented server-sent-events
   shape, citing whichever retrieved passage holds the answer (no key, no network);
2. one that grounded refuses before calling any model;
3. one answered by grounded's no-key extractive answerer.

    pip install -e ../grounded/api        # or from github.com/mohsinaliwork686-rgb/grounded
    python examples/grounded_trace.py     # writes examples/traces/grounded.jsonl
    agent-trace show examples/traces/grounded.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anthropic
import httpx2
from grounded.app import Components, ask_events
from grounded.config import Settings
from grounded.embed import Embedder, HashingEmbedder
from grounded.generate import AnswerModel, ClaudeAnswerer, ExtractiveAnswerer
from grounded.index import ingest_folder
from grounded.store import Hit, MemoryStore
from grounded.verify import Entailment, NliModel, OverlapNli

from agent_trace import traced_llm, traced_retrieval, traced_run, traced_step
from agent_trace.export import configure

HERE = Path(__file__).resolve().parent
TRACE = HERE / "traces" / "grounded.jsonl"
DOCS = HERE.parent.parent / "grounded" / "demo" / "docs"

# With the hashing embedder the answerable demo questions score 0.33 and above and the
# unanswerable ones about 0.2, so grounded's own end-to-end test uses 0.3 (the real threshold,
# 0.55, is measured for the real embedding model).
THRESHOLD = 0.3

ANSWERED_BY_CLAUDE = "How long are carbon frames covered for?"
REFUSED = "Do you match online prices?"
ANSWERED_EXTRACTIVELY = "Can I return a bike I've ridden 30 km?"

CLAUDE_ANSWER = "Carbon frames are covered for 5 years."
EVIDENCE = "Carbon frames are covered for 5 years"

# ----------------------------------------------------------------------------- traced parts


class TracedEmbedder:
    def __init__(self, inner: Embedder) -> None:
        self.inner = inner
        attributes = {"gen_ai.operation.name": "embeddings", "gen_ai.request.model": inner.name}
        self.encode = traced_step(f"embeddings {inner.name}", **attributes)(inner.encode)

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def dimensions(self) -> int:
        return self.inner.dimensions


class TracedStore:
    def __init__(self, inner: MemoryStore) -> None:
        self.inner = inner

    @traced_retrieval
    def search(self, vector: Any, k: int) -> list[Hit]:
        return self.inner.search(vector, k)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class TracedAnswerer:
    def __init__(self, inner: AnswerModel, provider: str | None) -> None:
        self.inner = inner
        if provider is None:  # not a model: grounded's extractive answer quotes the passages
            self.stream = traced_step(f"answer {inner.name}")(inner.stream)
        else:
            self.stream = traced_llm(provider=provider, model=inner.name)(inner.stream)

    @property
    def name(self) -> str:
        return self.inner.name


class TracedNli:
    def __init__(self, inner: NliModel) -> None:
        self.inner = inner

    @property
    def name(self) -> str:
        return self.inner.name

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[Entailment]:
        with traced_step(f"verify {self.inner.name}", **{"grounded.nli.pairs": len(pairs)}):
            return self.inner.predict(pairs)


# ----------------------------------------------------------------------------- Claude, offline


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def streamed_answer(request: dict[str, Any]) -> str:
    """A streaming Messages API response, written by hand in the documented event shape: an empty
    thinking block (Opus 5.5 thinks; the default display omits the text), then the answer with a
    citation of the retrieved passage that holds the evidence."""
    documents = [b for b in request["messages"][0]["content"] if b["type"] == "document"]
    index = next(i for i, d in enumerate(documents) if EVIDENCE in d["source"]["data"])
    start = documents[index]["source"]["data"].index(EVIDENCE)
    citation = {
        "type": "char_location",
        "cited_text": EVIDENCE,
        "document_index": index,
        "document_title": documents[index]["title"],
        "start_char_index": start,
        "end_char_index": start + len(EVIDENCE),
    }
    message = {
        "id": "msg_recorded_grounded",
        "type": "message",
        "role": "assistant",
        "model": request["model"],
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 1846, "output_tokens": 3},
    }
    return "".join(
        [
            sse("message_start", {"type": "message_start", "message": message}),
            sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                },
            ),
            sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "signature_delta", "signature": "recorded-signature"},
                },
            ),
            sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
            sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {"type": "text", "text": "", "citations": []},
                },
            ),
            sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "citations_delta", "citation": citation},
                },
            ),
            sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "text_delta", "text": CLAUDE_ANSWER},
                },
            ),
            sse("content_block_stop", {"type": "content_block_stop", "index": 1}),
            sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 187},
                },
            ),
            sse("message_stop", {"type": "message_stop"}),
        ]
    )


def offline_claude() -> anthropic.Anthropic:
    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        assert body.get("stream") is True, "grounded streams its answers"
        return httpx2.Response(
            200,
            content=streamed_answer(body).encode(),
            headers={"content-type": "text/event-stream", "request-id": "req_recorded"},
        )

    return anthropic.Anthropic(
        api_key="offline-no-key",
        max_retries=0,
        open_telemetry=False,  # @traced_llm is the inference span; see the README
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )


# ----------------------------------------------------------------------------- the questions


def summarise(events: Sequence[str]) -> dict[str, Any]:
    """What grounded said, from its server-sent events."""
    parsed = []
    for chunk in events:
        name = chunk.split("\n", 1)[0].removeprefix("event: ")
        data = json.loads(chunk.split("data: ", 1)[1])
        parsed.append((name, data))
    verdicts = [d["verdict"] for n, d in parsed if n == "verdict"]
    refused = next((d for n, d in parsed if n == "refused"), None)
    text = "".join(d["text"] for n, d in parsed if n == "text")
    return {"text": text, "refused": refused, "verdicts": verdicts}


def ask(question: str, parts: Components) -> dict[str, Any]:
    with traced_run("grounded", kind="workflow", description="answer from documents") as span:
        outcome = summarise(list(ask_events(question, parts)))
        if outcome["refused"]:
            span.set_attribute("grounded.outcome", "refused")
            span.set_attribute("grounded.refused.reason", outcome["refused"]["reason"])
        else:
            span.set_attribute("grounded.outcome", "answered")
            for verdict in ("supported", "not_supported", "no_citation"):
                count = outcome["verdicts"].count(verdict)
                span.set_attribute(f"grounded.sentences.{verdict}", count)
    return outcome


def parts_with(answerer: AnswerModel, provider: str | None, store: MemoryStore) -> Components:
    return Components(
        store=TracedStore(store),
        embedder=TracedEmbedder(HashingEmbedder()),
        answerer=TracedAnswerer(answerer, provider),
        nli=TracedNli(OverlapNli()),
        settings=Settings(refusal_threshold=THRESHOLD),
    )


def run(docs: Path) -> None:
    store = MemoryStore()
    report = ingest_folder(docs, store, HashingEmbedder())
    print(f"indexed {report.count('added')} demo documents from {docs}")
    claude = ClaudeAnswerer(client=offline_claude())
    for question, answerer, provider in (
        (ANSWERED_BY_CLAUDE, claude, "anthropic"),
        (REFUSED, claude, "anthropic"),
        (ANSWERED_EXTRACTIVELY, ExtractiveAnswerer(), None),
    ):
        outcome = ask(question, parts_with(answerer, provider, store))
        refused = outcome["refused"]
        said = f"refused ({refused['reason']})" if refused else outcome["text"]
        print(f"Q: {question}\nA: {said[:160]}\n   verdicts: {outcome['verdicts']}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--docs", type=Path, default=DOCS, help="grounded's demo/docs folder")
    parser.add_argument("--out", type=Path, default=TRACE)
    args = parser.parse_args()
    if not args.docs.is_dir():
        raise SystemExit(f"no documents at {args.docs}: pass --docs path/to/grounded/demo/docs")
    args.out.unlink(missing_ok=True)
    tracing = configure(service_name="grounded", json_path=args.out)
    run(args.docs)
    tracing.shutdown()
    print(f"trace written to {args.out}")


if __name__ == "__main__":
    main()
