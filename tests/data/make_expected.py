"""Write tests/data/expected.json: what the Python reader makes of each shared trace file.

The viewer's JavaScript model is tested against the same file (tests/js/model.test.js), so the
two readers are held to one answer. Run it after adding or regenerating a trace file:

    python tests/data/make_expected.py
"""

from __future__ import annotations

import json
from pathlib import Path

from agent_trace.traces import load

ROOT = Path(__file__).resolve().parents[2]
FILES = sorted(
    [
        *ROOT.glob("tests/data/*.jsonl"),
        # What Jaeger's query API returned for one of the support agent's traces.
        ROOT / "tests" / "data" / "from-jaeger.json",
        *ROOT.glob("examples/traces/*.jsonl"),
    ],
    key=lambda p: p.relative_to(ROOT).as_posix(),
)


def expected() -> dict[str, object]:
    out: dict[str, object] = {}
    for path in FILES:
        traces = []
        for trace in load(path):
            t = trace.totals
            traces.append(
                {
                    "traceId": trace.trace_id,
                    "name": trace.name,
                    "totals": {
                        "durationMs": round(t.duration_ms, 3),
                        "llmCalls": t.llm_calls,
                        "toolCalls": t.tool_calls,
                        "inputTokens": t.input_tokens,
                        "outputTokens": t.output_tokens,
                        "costUsd": None if t.cost_usd is None else round(t.cost_usd, 9),
                        "unpricedCalls": t.unpriced_calls,
                        "errors": t.errors,
                        "retries": t.retries,
                    },
                    "spans": [
                        [node.name, node.depth, node.counted, node.retry] for node in trace.walk()
                    ],
                }
            )
        out[path.relative_to(ROOT).as_posix()] = traces
    return out


if __name__ == "__main__":
    target = ROOT / "tests" / "data" / "expected.json"
    target.write_text(json.dumps(expected(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {target}")
