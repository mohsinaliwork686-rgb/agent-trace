// agent-trace viewer: drawing. The data model is model.js; everything shown here comes from it.
// Every string from a trace goes in with textContent, never innerHTML: span names, attribute
// values and error messages are untrusted text.
(function () {
  "use strict";

  const T = globalThis.AgentTrace;
  const $ = (id) => document.getElementById(id);
  const CATEGORY_LABELS = {
    run: "runs",
    llm: "model calls",
    tool: "tool calls",
    retrieval: "retrieval",
    embeddings: "embeddings",
    other: "other steps",
  };
  const KEY_COLOURS = { run: "--run", llm: "--llm", tool: "--tool", retrieval: "--retrieval" };

  const state = {
    traces: [],
    trace: null,
    selected: null,
    filter: { categories: null, errorsOnly: false, text: "" },
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function colourOf(category) {
    return "var(" + (KEY_COLOURS[category] || "--other") + ")";
  }

  // ------------------------------------------------------------------ loading

  function load(text, source) {
    let traces;
    try {
      traces = T.parse(text);
    } catch (error) {
      $("source").textContent = "Could not read " + source + ": " + error.message;
      return;
    }
    state.traces = traces;
    $("source").textContent = traces.length
      ? source + " · " + traces.length + (traces.length === 1 ? " trace" : " traces")
      : source + " has no spans.";
    $("empty").hidden = traces.length > 0;
    $("traces").hidden = traces.length < 2;
    drawTraceList();
    if (traces.length) choose(traces[0]);
  }

  function readFile(file) {
    const reader = new FileReader();
    reader.onload = () => load(String(reader.result), file.name);
    reader.readAsText(file);
  }

  // ------------------------------------------------------------------ trace list

  function summaryText(t) {
    const parts = [
      t.totals.llmCalls + " model " + (t.totals.llmCalls === 1 ? "call" : "calls"),
      t.totals.toolCalls + " tool " + (t.totals.toolCalls === 1 ? "call" : "calls"),
      T.formatMoney(t.totals.costUsd),
    ];
    if (t.totals.errors) parts.push(t.totals.errors + (t.totals.errors === 1 ? " error" : " errors"));
    if (t.totals.retries) parts.push(t.totals.retries + (t.totals.retries === 1 ? " retry" : " retries"));
    return parts.join(" · ");
  }

  function drawTraceList() {
    const list = $("trace-list");
    list.replaceChildren();
    for (const t of state.traces) {
      const item = el("li");
      const button = el("button", "trace-item");
      button.type = "button";
      button.append(
        el("span", "what", t.name),
        el("span", "when num", T.formatDuration(t.durationMs)),
        el("span", "sum", summaryText(t)),
      );
      button.addEventListener("click", () => choose(t));
      t.button = button;
      item.append(button);
      list.append(item);
    }
  }

  function choose(trace) {
    state.trace = trace;
    state.selected = null;
    for (const t of state.traces) {
      if (t.button) t.button.setAttribute("aria-current", t === trace ? "true" : "false");
    }
    $("details").hidden = true;
    drawTrace();
  }

  // ------------------------------------------------------------------ one trace

  function drawTrace() {
    const t = state.trace;
    $("trace").hidden = false;
    $("trace-name").textContent = t.name;
    const when = t.startedAt.toISOString().replace("T", " ").replace(/\.\d+Z$/, " UTC");
    $("trace-meta").textContent = [t.service, when, "trace " + t.traceId.slice(0, 12)]
      .filter(Boolean)
      .join(" · ");

    const stats = $("stats");
    stats.replaceChildren();
    const tot = t.totals;
    const cost = T.formatMoney(tot.costUsd) + (tot.unpricedCalls && tot.costUsd !== null ? " +" : "");
    const entries = [
      ["Took", T.formatDuration(tot.durationMs)],
      ["Model calls", tot.llmCalls + (tot.retries ? " (" + tot.retries + " retried)" : "")],
      ["Tool calls", tot.toolCalls],
      ["Tokens in / out", T.formatCount(tot.inputTokens) + " / " + T.formatCount(tot.outputTokens)],
      ["Cost", cost],
      ["Errors", tot.errors],
    ];
    for (const [label, value] of entries) {
      const box = el("div");
      box.append(el("dt", null, label), el("dd", null, value));
      stats.append(box);
    }
    drawFilters();
    drawRows();
  }

  function drawFilters() {
    const present = new Set(state.trace.spans.map((s) => s.category));
    const holder = $("category-filters");
    holder.replaceChildren();
    if (!state.filter.categories) state.filter.categories = new Set(present);
    for (const category of ["run", "llm", "tool", "retrieval", "embeddings", "other"]) {
      if (!present.has(category)) continue;
      const label = el("label", "chip");
      const box = el("input");
      box.type = "checkbox";
      box.checked = state.filter.categories.has(category);
      box.addEventListener("change", () => {
        if (box.checked) state.filter.categories.add(category);
        else state.filter.categories.delete(category);
        drawRows();
      });
      const key = el("span", "key");
      key.style.background = colourOf(category);
      label.append(box, key, document.createTextNode(CATEGORY_LABELS[category]));
      holder.append(label);
    }
  }

  function ticks(totalMs, most) {
    const steps = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 60000];
    const step = steps.find((s) => totalMs / s <= most) || 120000;
    const out = [];
    for (let v = 0; v <= totalMs + 1e-9; v += step) out.push(v);
    return out;
  }

  function drawRows() {
    const t = state.trace;
    const total = Math.max(t.durationMs, 0.001);
    const axis = $("axis");
    const marks = ticks(total, Math.max(2, Math.min(5, Math.floor((axis.clientWidth || 400) / 80))));
    axis.replaceChildren();
    for (const v of marks) {
      const tick = el("span", "tick", v === 0 ? "0" : T.formatDuration(v));
      tick.style.left = (100 * v) / total + "%";
      axis.append(tick);
    }

    const body = $("rows");
    body.replaceChildren();
    const visible = T.rows(t, state.filter);
    if (!visible.length) {
      body.append(el("p", "meta", "No spans match the filter."));
      return;
    }
    for (const { span, context } of visible) {
      const row = el("button", "row" + (context ? " context" : ""));
      row.type = "button";
      row.setAttribute("role", "row");
      row.setAttribute("aria-selected", span === state.selected ? "true" : "false");

      const name = el("span", "name");
      name.setAttribute("role", "cell");
      name.style.paddingLeft = Math.min(span.depth, 8) * 14 + "px";
      const label = el("span", "label", span.name);
      label.title = span.name;
      name.append(label);
      if (span.retry) name.append(el("span", "badge", "retry " + span.attempt));
      if (span.status === "error") {
        name.append(el("span", "badge error", span.attributes["error.type"] || "error"));
      }
      if (span.category === "llm" && !span.counted) name.append(el("span", "badge", "nested"));

      const took = el("span", "num", T.formatDuration(span.durationMs));
      took.setAttribute("role", "cell");
      const cost = el("span", "num cost", costText(span));
      cost.setAttribute("role", "cell");

      const track = el("span", "track");
      track.setAttribute("role", "cell");
      for (const v of marks.slice(1)) {
        const line = el("span", "gridline");
        line.style.left = (100 * v) / total + "%";
        track.append(line);
      }
      const bar = el("span", "bar " + span.category);
      if (span.status === "error") bar.classList.add("error");
      bar.style.left = (100 * span.startMs) / total + "%";
      bar.style.width = Math.max((100 * span.durationMs) / total, 0.2) + "%";
      track.append(bar);

      row.dataset.spanId = span.spanId;
      row.append(name, took, cost, track);
      row.addEventListener("click", () => select(span, row));
      row.addEventListener("pointermove", (event) => showTooltip(span, event.clientX, event.clientY));
      row.addEventListener("pointerleave", hideTooltip);
      row.addEventListener("focus", () => {
        const box = row.getBoundingClientRect();
        showTooltip(span, box.left + box.width * 0.6, box.top);
      });
      row.addEventListener("blur", hideTooltip);
      body.append(row);
    }
  }

  function costText(span) {
    const a = span.attributes;
    const parts = [];
    const input = a["gen_ai.usage.input_tokens"];
    const output = a["gen_ai.usage.output_tokens"];
    if (typeof input === "number" || typeof output === "number") {
      parts.push(T.formatCount(input || 0) + " / " + T.formatCount(output || 0));
    }
    if (typeof a["agent_trace.cost.usd"] === "number") parts.push(T.formatMoney(a["agent_trace.cost.usd"]));
    return parts.join(" · ");
  }

  // ------------------------------------------------------------------ tooltip and details

  function showTooltip(span, x, y) {
    const tip = $("tooltip");
    tip.replaceChildren();
    tip.append(el("strong", null, T.formatDuration(span.durationMs)));
    const line = el("span", "line");
    const stroke = el("span", "stroke");
    stroke.style.background = colourOf(span.category);
    line.append(stroke, document.createTextNode(span.name));
    tip.append(line);
    tip.append(el("span", "line", "starts at " + T.formatDuration(span.startMs)));
    const cost = costText(span);
    if (cost) tip.append(el("span", "line", "tokens in / out · cost: " + cost));
    if (span.status === "error") {
      tip.append(el("span", "line", "✕ failed: " + (span.attributes["error.type"] || "error")));
    }
    tip.hidden = false;
    const width = tip.offsetWidth;
    const left = Math.min(x + 14, window.innerWidth - width - 8);
    tip.style.left = Math.max(8, left) + "px";
    tip.style.top = Math.max(8, y - tip.offsetHeight - 10) + "px";
  }

  function hideTooltip() {
    $("tooltip").hidden = true;
  }

  function show(value) {
    if (typeof value === "string") return value;
    return JSON.stringify(value, null, 2);
  }

  function keyValues(map) {
    const list = el("dl", "kv");
    for (const key of Object.keys(map).sort()) {
      list.append(el("dt", null, key), el("dd", null, show(map[key])));
    }
    return list;
  }

  function select(span, row) {
    state.selected = span;
    try {
      history.replaceState(null, "", "#span=" + span.spanId);
    } catch (ignored) {
      // Some file:// contexts refuse; the link is a convenience.
    }
    for (const other of document.querySelectorAll(".row")) other.setAttribute("aria-selected", "false");
    row.setAttribute("aria-selected", "true");
    $("details").hidden = false;
    $("details-name").textContent = span.name;
    const meta = [
      span.kind,
      "took " + T.formatDuration(span.durationMs),
      "started at " + T.formatDuration(span.startMs),
      "status " + span.status,
      span.scope,
    ];
    $("details-meta").textContent = meta.filter(Boolean).join(" · ");
    const body = $("details-body");
    body.replaceChildren();
    if (span.statusMessage) {
      body.append(el("h3", null, "Status message"), el("p", null, span.statusMessage));
    }
    body.append(el("h3", null, "Attributes"), keyValues(span.attributes));
    for (const event of span.events) {
      const box = el("div", "event");
      box.append(el("h3", null, event.name + " at " + T.formatDuration(event.timeMs)), keyValues(event.attributes));
      body.append(box);
    }
    const narrow = window.matchMedia && window.matchMedia("(max-width: 1099px)").matches;
    if (narrow && $("details").scrollIntoView) $("details").scrollIntoView({ block: "nearest" });
  }

  // ------------------------------------------------------------------ wiring

  $("file").addEventListener("change", (event) => {
    const file = event.target.files && event.target.files[0];
    if (file) readFile(file);
  });
  for (const name of ["dragenter", "dragover"]) {
    document.addEventListener(name, (event) => {
      event.preventDefault();
      $("empty").classList.add("dragging");
    });
  }
  document.addEventListener("dragleave", () => $("empty").classList.remove("dragging"));
  document.addEventListener("drop", (event) => {
    event.preventDefault();
    $("empty").classList.remove("dragging");
    const file = event.dataTransfer && event.dataTransfer.files[0];
    if (file) readFile(file);
  });
  $("errors-only").addEventListener("change", (event) => {
    state.filter.errorsOnly = event.target.checked;
    if (state.trace) drawRows();
  });
  $("search").addEventListener("input", (event) => {
    state.filter.text = event.target.value;
    if (state.trace) drawRows();
  });
  $("details-close").addEventListener("click", () => {
    $("details").hidden = true;
    state.selected = null;
    if (state.trace) drawRows();
  });
  $("theme").addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.dataset.theme
      ? root.dataset.theme === "dark"
      : !!window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
  });

  // #span=<id or the start of one> opens that span's trace with the span's details shown.
  function openLinkedSpan() {
    const match = /(?:^|[#&])span=([0-9a-f]+)/.exec(location.hash || "");
    if (!match) return;
    for (const trace of state.traces) {
      const span = trace.spans.find((s) => s.spanId.startsWith(match[1]));
      if (!span) continue;
      choose(trace);
      const row = [...document.querySelectorAll("#rows .row")].find(
        (r) => r.dataset.spanId === span.spanId,
      );
      if (row) select(span, row);
      return;
    }
  }

  // A page written by `agent-trace html` carries its trace file inline.
  const embedded = document.getElementById("trace-data");
  if (embedded) {
    const data = JSON.parse(embedded.textContent);
    load(data.text, data.name);
    openLinkedSpan();
  }
})();
