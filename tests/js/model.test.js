// The viewer's data model, against the answers the Python reader gives (tests/data/expected.json).
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

import "../../src/agent_trace/viewer/model.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const T = globalThis.AgentTrace;
const expected = JSON.parse(readFileSync(join(ROOT, "tests/data/expected.json"), "utf8"));

function walk(trace) {
  const out = [];
  const visit = (node) => {
    out.push([node.name, node.depth, node.counted, node.retry]);
    node.children.forEach(visit);
  };
  trace.roots.forEach(visit);
  return out;
}

describe.each(Object.keys(expected))("%s", (file) => {
  const traces = T.parse(readFileSync(join(ROOT, file), "utf8"));

  it("has the same traces as the Python reader, in the same order", () => {
    expect(traces.map((t) => t.traceId)).toEqual(expected[file].map((t) => t.traceId));
    expect(traces.map((t) => t.name)).toEqual(expected[file].map((t) => t.name));
  });

  it("has the same tree, the same counted calls and the same retries", () => {
    traces.forEach((trace, i) => expect(walk(trace)).toEqual(expected[file][i].spans));
  });

  it("has the same totals", () => {
    traces.forEach((trace, i) => {
      const want = expected[file][i].totals;
      const got = trace.totals;
      for (const key of Object.keys(want)) {
        if (typeof want[key] === "number" && !Number.isInteger(want[key])) {
          expect(got[key], key).toBeCloseTo(want[key], 6);
        } else {
          expect(got[key], key).toEqual(want[key]);
        }
      }
    });
  });
});

describe("parsing", () => {
  const line = readFileSync(join(ROOT, "tests/data/retry-and-sdk.jsonl"), "utf8").trim();

  it("keeps a span delivered twice only once", () => {
    const [once] = T.parse(line);
    const [twice] = T.parse(line + "\n" + line + "\n");
    expect(twice.spans.length).toBe(once.spans.length);
    expect(twice.totals).toEqual(once.totals);
  });

  it("reads one pretty-printed export request as well as JSON lines", () => {
    const pretty = JSON.stringify(JSON.parse(line), null, 2);
    expect(T.parse(pretty)[0].totals).toEqual(T.parse(line)[0].totals);
  });

  it("reads typed attribute values", () => {
    const [trace] = T.parse(line);
    const chat = trace.spans.find((s) => s.attributes["agent_trace.attempt"] === 2);
    expect(chat.attributes["gen_ai.usage.input_tokens"]).toBe(1000);
    expect(chat.attributes["gen_ai.response.finish_reasons"]).toEqual(["end_turn"]);
    expect(chat.kind).toBe("client");
    expect(chat.category).toBe("llm");
  });

  it("returns nothing for an empty file and throws on a broken one", () => {
    expect(T.parse("  \n")).toEqual([]);
    expect(() => T.parse("{not json")).toThrow();
  });
});

describe("filtering rows", () => {
  const [trace] = T.parse(readFileSync(join(ROOT, "tests/data/retry-and-sdk.jsonl"), "utf8"));

  it("lists every span depth first with no filter", () => {
    expect(T.rows(trace).map((r) => r.span.name)).toEqual(walk(trace).map((w) => w[0]));
  });

  it("keeps the ancestors of a match as context", () => {
    const rows = T.rows(trace, { errorsOnly: true });
    expect(rows.map((r) => [r.span.name, r.context])).toEqual([
      ["invoke_agent support agent", true],
      ["chat claude-opus-5-5", false],
      ["execute_tool lookup", false],
    ]);
  });

  it("filters by category and by name", () => {
    const tools = T.rows(trace, { categories: new Set(["tool"]) });
    expect(tools.filter((r) => !r.context).map((r) => r.span.name)).toEqual(["execute_tool lookup"]);
    const named = T.rows(trace, { text: "MESSAGES" });
    expect(named.filter((r) => !r.context).map((r) => r.span.name)).toEqual(["anthropic.messages.create"]);
  });
});

describe("formatting", () => {
  it("formats durations, money and counts", () => {
    expect(T.formatDuration(0.42)).toBe("0.4 ms");
    expect(T.formatDuration(250)).toBe("250 ms");
    expect(T.formatDuration(1840)).toBe("1.84 s");
    expect(T.formatMoney(null)).toBe("no price");
    expect(T.formatMoney(0.00602)).toBe("$0.0060");
    expect(T.formatMoney(12.5)).toBe("$12.50");
    expect(T.formatCount(1000)).toBe("1,000");
    expect(T.formatCount(25300)).toBe("25.3K");
  });
});
