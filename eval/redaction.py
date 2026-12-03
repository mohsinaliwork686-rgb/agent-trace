"""The redaction check: seeded fake secrets through real traced calls, searched for in the export.

Every payload in ``redaction_corpus.py`` (written and committed before the redactor) goes through a
real traced call in the place it belongs: a prompt or system prompt into ``@traced_llm``'s request,
an answer out of it, tool arguments into ``@traced_tool``, a tool result out of it, an exception
message raised from a tool. The spans go through the real JSON lines exporter to a file, and the
file is read back and every seeded value searched for in its decoded text.

- a **secret** is **caught** when it is not in the exported file, **missed** when it is;
- a **look-alike** to keep is **masked needlessly** when it is not in the file.

Three settings:

1. **content off** (the default): nothing but exception messages is recorded at all;
2. **content on, redaction on**: the measurement;
3. **content on, redaction off**: the control. Every seeded value must be found here, or the
   search itself is broken and the other numbers mean nothing.

Exception messages are recorded, and redacted, in every setting except the control.

    python eval/redaction.py     # writes results/redaction.json
"""

from __future__ import annotations

import contextlib
import json
import tempfile
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anthropic.types import Message
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from redaction_corpus import Payload, payloads

from agent_trace import config, instrument, traced_llm, traced_tool
from agent_trace.export import JsonLinesSpanExporter
from agent_trace.traces import load

RESULTS = Path(__file__).resolve().parent / "results"

SETTINGS = {
    "content off (default)": config.Settings(),
    "content on, redaction on": config.Settings(capture_content=True),
    "content on, redaction off (control)": config.Settings(capture_content=True, redact=False),
}


def answer(text: str) -> Message:
    return Message.model_validate(
        {
            "id": "msg_redaction",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 20},
        }
    )


@traced_llm(provider="anthropic")
def ask(
    messages: list[dict[str, str]],
    system: str | None = None,
    model: str = "claude-opus-5-5",
    reply: str = "OK.",
) -> Message:
    return answer(reply)


@traced_tool
def tool_with_arguments(**arguments: Any) -> str:
    return "done"


@traced_tool
def tool_returning(value: Any) -> Any:
    return value


@traced_tool
def tool_failing(message: str) -> None:
    raise RuntimeError(message)


def send(payload: Payload) -> None:
    """Put the payload where it belongs in a real traced call."""
    calls: dict[str, Callable[[], object]] = {
        "prompt": lambda: ask([{"role": "user", "content": payload.content}]),
        "system": lambda: ask([{"role": "user", "content": "Hi"}], system=payload.content),
        "output": lambda: ask([{"role": "user", "content": "Hi"}], reply=payload.content),
        "tool_arguments": lambda: tool_with_arguments(**payload.content),
        "tool_result": lambda: tool_returning(payload.content),
    }
    if payload.where == "exception":
        with contextlib.suppress(RuntimeError):
            tool_failing(payload.content)
        return
    calls[payload.where]()


def exported_text(path: Path) -> str:
    """Every string in the exported file, decoded: names, attribute values and keys, events."""
    parts: list[str] = []

    def collect(value: Any) -> None:
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, dict):
            for key, item in value.items():
                parts.append(str(key))
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    for trace in load(path):
        for span in trace.spans:
            parts.append(span.name)
            collect(span.attributes)
            for event in span.events:
                collect(event.attributes)
            if span.status_message:
                parts.append(span.status_message)
    return "\n".join(parts)


def run_payload(payload: Payload, settings: config.Settings, folder: Path) -> str:
    path = folder / f"{payload.id}.jsonl"
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(JsonLinesSpanExporter(path)))
    with instrument.use_tracer_provider(provider), config.use_settings(settings):
        send(payload)
    provider.shutdown()
    return exported_text(path)


@dataclass
class Tally:
    seeded: int = 0
    found: int = 0


def total(kinds: list[dict[str, Any]], label: str, shaped: bool | None = None) -> dict[str, int]:
    rows = [k for k in kinds if k["label"] == label and shaped in (None, k["shaped"])]
    return {
        "seeded": sum(r["seeded"] for r in rows),
        "in_export": sum(r["in_export"] for r in rows),
    }


def evaluate() -> dict[str, Any]:
    report: dict[str, Any] = {"settings": {}}
    folder = Path(tempfile.mkdtemp(prefix="agent-trace-redaction-"))
    for name, settings in SETTINGS.items():
        by_kind: dict[tuple[str, str, bool], Tally] = defaultdict(Tally)
        misses: list[dict[str, str]] = []
        for payload in payloads():
            text = run_payload(payload, settings, folder / name.split(" (")[0].replace(" ", "-"))
            for seed in payload.seeds:
                tally = by_kind[(seed.label, seed.kind, seed.shaped)]
                tally.seeded += 1
                if seed.value in text:
                    tally.found += 1
                    if seed.label == "secret":
                        misses.append({"payload": payload.id, "kind": seed.kind})
        kinds = [
            {
                "label": label,
                "kind": kind,
                "shaped": shaped,
                "seeded": tally.seeded,
                "in_export": tally.found,
            }
            for (label, kind, shaped), tally in sorted(by_kind.items())
        ]

        report["settings"][name] = {
            "secrets_with_a_shape": total(kinds, "secret", True),
            "secrets_without_a_shape": total(kinds, "secret", False),
            "look_alikes_to_keep": total(kinds, "keep"),
            "kinds": kinds,
            "missed": misses,
        }
    return report


def line(name: str, totals: dict[str, Any]) -> str:
    shaped = totals["secrets_with_a_shape"]
    unshaped = totals["secrets_without_a_shape"]
    keep = totals["look_alikes_to_keep"]
    caught = shaped["seeded"] - shaped["in_export"]
    caught_unshaped = unshaped["seeded"] - unshaped["in_export"]
    return (
        f"{name:<38} secrets kept out: shaped {caught:>2}/{shaped['seeded']}, "
        f"unshaped {caught_unshaped}/{unshaped['seeded']}   "
        f"look-alikes still readable {keep['in_export']:>2}/{keep['seeded']}"
    )


def main() -> None:
    report = evaluate()
    corpus = payloads()
    print(f"{len(corpus)} payloads, {sum(len(p.seeds) for p in corpus)} seeded values")
    for name, totals in report["settings"].items():
        print(line(name, totals))
    control = report["settings"]["content on, redaction off (control)"]
    for group in ("secrets_with_a_shape", "secrets_without_a_shape", "look_alikes_to_keep"):
        if control[group]["in_export"] != control[group]["seeded"]:
            raise SystemExit(f"the control lost {group}: the search is broken")
    measured = report["settings"]["content on, redaction on"]
    print("missed with redaction on:", ", ".join(sorted({m["kind"] for m in measured["missed"]})))
    out = RESULTS / "redaction.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report["payloads"] = len(corpus)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
