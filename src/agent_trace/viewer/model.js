// agent-trace viewer: the data model. No DOM, so Node can test it (tests/js/model.test.js).
//
// Turns OTLP/JSON (one export request, or one per line as agent-trace and the Collector's file
// exporter write them) into traces, with the same rules as src/agent_trace/traces.py:
// - a span's category comes from gen_ai.operation.name;
// - tokens, cost and model calls are summed over inference spans with no inference span above
//   them (a nested one, such as the Anthropic SDK's own span, is the same call counted once);
// - a span is a retry when agent_trace.attempt > 1 and the sibling before it with the same name
//   failed;
// - a span delivered twice (same trace and span id) is kept once.
//
// A classic script, not a module, so the page also works opened straight from disk.
(function (root) {
  "use strict";

  const INFERENCE = new Set(["chat", "text_completion", "generate_content"]);
  const CATEGORIES = {
    invoke_agent: "run",
    invoke_workflow: "run",
    execute_tool: "tool",
    retrieval: "retrieval",
    embeddings: "embeddings",
  };
  const KINDS = ["unspecified", "internal", "server", "client", "producer", "consumer"];
  const STATUSES = ["unset", "ok", "error"];

  function value(any) {
    if (any == null) return null;
    if ("stringValue" in any) return any.stringValue;
    if ("boolValue" in any) return any.boolValue;
    if ("intValue" in any) {
      const n = Number(any.intValue);
      return Number.isSafeInteger(n) ? n : String(any.intValue);
    }
    if ("doubleValue" in any) return Number(any.doubleValue);
    if ("arrayValue" in any) return (any.arrayValue.values || []).map(value);
    if ("kvlistValue" in any) return attributes(any.kvlistValue.values);
    if ("bytesValue" in any) return "<" + any.bytesValue.length + " base64 characters>";
    return null;
  }

  function attributes(list) {
    const out = {};
    for (const kv of list || []) out[kv.key] = value(kv.value);
    return out;
  }

  // Jaeger's query API (/api/v3/traces) returns the same OTLP/JSON inside a "result" field.
  function unwrap(data) {
    return data && !data.resourceSpans && data.result ? data.result : data;
  }

  function requests(text) {
    const trimmed = String(text || "").trim();
    if (!trimmed) return [];
    try {
      return [unwrap(JSON.parse(trimmed))];
    } catch (whole) {
      if (!trimmed.includes("\n")) throw whole;
    }
    return trimmed
      .split("\n")
      .filter((line) => line.trim())
      .map((line) => unwrap(JSON.parse(line)));
  }

  function category(operation) {
    if (INFERENCE.has(operation)) return "llm";
    return CATEGORIES[operation] || "other";
  }

  function number(attrs, name) {
    const v = attrs[name];
    return typeof v === "number" && Number.isFinite(v) ? v : null;
  }

  function parse(text) {
    const seen = new Map();
    for (const request of requests(text)) {
      for (const rs of request.resourceSpans || []) {
        const resource = attributes((rs.resource || {}).attributes);
        const service = typeof resource["service.name"] === "string" ? resource["service.name"] : null;
        for (const ss of rs.scopeSpans || []) {
          const scope = (ss.scope || {}).name || "";
          for (const s of ss.spans || []) {
            const key = s.traceId + "/" + s.spanId;
            if (seen.has(key)) continue;
            const attrs = attributes(s.attributes);
            const operation = typeof attrs["gen_ai.operation.name"] === "string"
              ? attrs["gen_ai.operation.name"] : null;
            const status = s.status || {};
            seen.set(key, {
              traceId: s.traceId,
              spanId: s.spanId,
              parentId: s.parentSpanId || "",
              name: s.name,
              kind: KINDS[s.kind || 0] || "unspecified",
              startNs: BigInt(s.startTimeUnixNano || "0"),
              endNs: BigInt(s.endTimeUnixNano || s.startTimeUnixNano || "0"),
              attributes: attrs,
              rawEvents: s.events || [],
              status: STATUSES[status.code || 0] || "unset",
              statusMessage: status.message || null,
              service,
              scope,
              operation,
              category: category(operation),
              attempt: number(attrs, "agent_trace.attempt"),
              children: [],
              depth: 0,
              retry: false,
              counted: false,
            });
          }
        }
      }
    }
    const byTrace = new Map();
    for (const span of seen.values()) {
      if (!byTrace.has(span.traceId)) byTrace.set(span.traceId, []);
      byTrace.get(span.traceId).push(span);
    }
    const traces = [...byTrace.entries()].map(([id, spans]) => build(id, spans));
    traces.sort((a, b) => (a.startNs < b.startNs ? -1 : a.startNs > b.startNs ? 1 : 0));
    return traces;
  }

  function build(traceId, spans) {
    spans.sort((a, b) => (a.startNs < b.startNs ? -1 : a.startNs > b.startNs ? 1 : 0));
    const start = spans.reduce((m, s) => (s.startNs < m ? s.startNs : m), spans[0].startNs);
    const end = spans.reduce((m, s) => (s.endNs > m ? s.endNs : m), spans[0].endNs);
    const ids = new Map(spans.map((s) => [s.spanId, s]));
    const roots = [];
    for (const span of spans) {
      span.startMs = Number(span.startNs - start) / 1e6;
      span.durationMs = Math.max(0, Number(span.endNs - span.startNs) / 1e6);
      span.events = span.rawEvents.map((e) => ({
        name: e.name,
        timeMs: Number(BigInt(e.timeUnixNano || "0") - start) / 1e6,
        attributes: attributes(e.attributes),
      }));
      delete span.rawEvents;
      const parent = ids.get(span.parentId);
      if (parent) parent.children.push(span);
      else roots.push(span);
    }
    mark(roots, 0, false);
    const service = (spans.find((s) => s.service) || {}).service || null;
    const trace = {
      traceId,
      name: roots.length ? roots[0].name : traceId,
      service,
      startNs: start,
      startedAt: new Date(Number(start / 1000000n)),
      durationMs: Number(end - start) / 1e6,
      spans,
      roots,
    };
    trace.totals = totals(trace);
    return trace;
  }

  function mark(nodes, depth, insideInference) {
    const previous = new Map();
    for (const node of nodes) {
      node.depth = depth;
      const inference = node.category === "llm";
      node.counted = inference && !insideInference;
      const before = previous.get(node.name);
      node.retry = node.attempt !== null && node.attempt > 1 && !!before && before.status === "error";
      previous.set(node.name, node);
      mark(node.children, depth + 1, insideInference || inference);
    }
  }

  function totals(trace) {
    const t = {
      durationMs: trace.durationMs,
      llmCalls: 0,
      toolCalls: 0,
      inputTokens: 0,
      outputTokens: 0,
      costUsd: null,
      unpricedCalls: 0,
      errors: 0,
      retries: 0,
    };
    let cost = 0;
    let priced = 0;
    for (const s of trace.spans) {
      if (s.status === "error") t.errors += 1;
      if (s.retry) t.retries += 1;
      if (s.category === "tool") t.toolCalls += 1;
      if (!s.counted) continue;
      t.llmCalls += 1;
      const input = number(s.attributes, "gen_ai.usage.input_tokens");
      const output = number(s.attributes, "gen_ai.usage.output_tokens");
      t.inputTokens += input || 0;
      t.outputTokens += output || 0;
      const dollars = number(s.attributes, "agent_trace.cost.usd");
      if (dollars !== null) {
        cost += dollars;
        priced += 1;
      } else if (input !== null || output !== null) {
        t.unpricedCalls += 1;
      }
    }
    t.costUsd = priced ? cost : null;
    return t;
  }

  // Depth-first rows to draw. With a filter, the matching spans and their ancestors (marked as
  // context, so the tree still reads) are kept.
  function rows(trace, filter) {
    const f = filter || {};
    const text = (f.text || "").trim().toLowerCase();
    const matches = (s) =>
      (!f.categories || f.categories.has(s.category)) &&
      (!f.errorsOnly || s.status === "error") &&
      (!text || s.name.toLowerCase().includes(text));
    const out = [];
    const visit = (node) => {
      const at = out.length;
      for (const child of node.children) visit(child);
      const below = out.length > at;
      const self = matches(node);
      if (self || below) out.splice(at, 0, { span: node, context: !self });
    };
    for (const r of trace.roots) visit(r);
    return out;
  }

  function formatDuration(ms) {
    if (ms >= 60000) return (ms / 60000).toFixed(1) + " min";
    if (ms >= 1000) return (ms / 1000).toFixed(2) + " s";
    if (ms >= 10) return Math.round(ms) + " ms";
    return ms.toFixed(1) + " ms";
  }

  function formatMoney(usd) {
    if (usd === null || usd === undefined) return "no price";
    if (usd === 0) return "$0";
    if (usd < 0.0001) return "<$0.0001";
    return usd < 1 ? "$" + usd.toFixed(4) : "$" + usd.toFixed(2);
  }

  function formatCount(n) {
    if (n >= 1e6) return (n / 1e6).toFixed(1).replace(/\.0$/, "") + "M";
    if (n >= 1e4) return (n / 1e3).toFixed(1).replace(/\.0$/, "") + "K";
    return n.toLocaleString("en-US");
  }

  root.AgentTrace = { parse, rows, formatDuration, formatMoney, formatCount, category };
})(typeof globalThis !== "undefined" ? globalThis : this);
