// @vitest-environment jsdom
// The real viewer page in jsdom: it draws an embedded trace, shows a span's details on click, and
// puts untrusted names on the page as text, never as markup.
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { beforeAll, describe, expect, it } from "vitest";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const VIEWER = join(ROOT, "src/agent_trace/viewer");
const HOSTILE = '<img src=x onerror="globalThis.pwned=1">';

beforeAll(async () => {
  const page = readFileSync(join(VIEWER, "index.html"), "utf8");
  const body = page.slice(page.indexOf("<body>") + 6, page.indexOf("</body>"));
  document.body.innerHTML = body.replace(/<script[^>]*><\/script>/g, "");
  const text = readFileSync(join(ROOT, "tests/data/retry-and-sdk.jsonl"), "utf8").replaceAll(
    "execute_tool lookup",
    HOSTILE.replaceAll('"', '\\"'),
  );
  const data = document.createElement("script");
  data.type = "application/json";
  data.id = "trace-data";
  data.textContent = JSON.stringify({ name: "retry-and-sdk.jsonl", text });
  document.body.append(data);
  await import("../../src/agent_trace/viewer/model.js");
  await import("../../src/agent_trace/viewer/app.js");
});

describe("the viewer page", () => {
  it("draws the embedded trace with its totals", () => {
    expect(document.getElementById("empty").hidden).toBe(true);
    expect(document.getElementById("trace-name").textContent).toBe("invoke_agent support agent");
    const stats = document.getElementById("stats").textContent;
    expect(stats).toContain("Model calls2 (1 retried)");
    expect(stats).toContain("Cost$0.0060");
    expect(document.querySelectorAll("#rows .row").length).toBe(5);
  });

  it("marks errors with a label, retries and nested calls with badges", () => {
    const badges = [...document.querySelectorAll("#rows .badge")].map((b) => b.textContent);
    expect(badges).toEqual(["529", "retry 2", "nested", "KeyError"]);
  });

  it("puts a hostile span name on the page as text", () => {
    expect(globalThis.pwned).toBeUndefined();
    expect(document.querySelector("#rows img")).toBeNull();
    const labels = [...document.querySelectorAll("#rows .label")].map((l) => l.textContent);
    expect(labels).toContain(HOSTILE);
  });

  it("shows a span's attributes and events when it is clicked", () => {
    const rows = [...document.querySelectorAll("#rows .row")];
    rows[1].click();
    expect(document.getElementById("details").hidden).toBe(false);
    const details = document.getElementById("details-body").textContent;
    expect(details).toContain("error.type");
    expect(details).toContain("529");
    expect(details).toContain("exception at");
    expect(rows[1].getAttribute("aria-selected")).toBe("true");
  });

  it("puts the selected span in the link, so it can be opened again", () => {
    const rows = [...document.querySelectorAll("#rows .row")];
    rows[2].click();
    expect(location.hash).toBe("#span=" + rows[2].dataset.spanId);
  });

  it("filters to errors only, keeping the run as context", () => {
    const box = document.getElementById("errors-only");
    box.checked = true;
    box.dispatchEvent(new Event("change"));
    const rows = [...document.querySelectorAll("#rows .row")];
    expect(rows.map((r) => r.classList.contains("context"))).toEqual([true, false, false]);
  });
});
