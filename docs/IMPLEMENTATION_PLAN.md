# agent-trace: implementation plan

Written on Thursday 3 December 2026, before any code.

> See what an agent actually did. Every tool call, retry and token, on one timeline.

## 1. Problem

An agent is a loop: ask a model, run the tool it asks for, hand back the result, ask again, until
it answers. A five-step run is five model calls and a handful of tool calls, each with its own
arguments, result, tokens, cost and time, plus any retries. When the final answer is wrong or the
bill is high, the question is always *which step*, and print statements don't answer it: they are a
wall of text with no structure, no timings and no totals.

Tracing answers it. Each step becomes a span on a timeline, nested under the run, with the model,
tokens, cost, how long it took and whether it failed. The industry standard for this is
OpenTelemetry, and it now has agreed attribute names for AI calls, so a trace written once can be
read by Jaeger, Grafana, Datadog, Langfuse or anything else that speaks OTLP.

agent-trace is a small Python library that adds those spans to agent code with a decorator or a
`with` block, following the standard names, plus a cost table, a JSON file exporter and a static
viewer, so it is useful with nothing else installed. Prompts and outputs are **not** recorded unless
you turn that on, and when you do, known kinds of secrets are masked before anything leaves the
process.

## 2. What version one does not have

- **No automatic patching of libraries.** It traces the functions you decorate. It never
  monkeypatches the Anthropic SDK, httpx or anything else.
- **No hosted service, no storage, no accounts.** Spans go to a JSON file or to an OTLP endpoint you
  run. It is not a LangSmith or Langfuse replacement.
- **No metrics or logs.** Traces only. The GenAI conventions also define token and duration
  metrics; they are a later step.
- **No tail sampling in the process.** "Keep every trace with an error" needs the whole trace
  first, which is a collector's job (section 4e).
- **Prices for Claude on the Claude API only.** Other models are priced only if you give their
  prices. Batch, fast mode, US-only inference and server tools like web search aren't priced.
- **No live demo site.** The viewer is a static page; publishing it is a later step.

## 3. What the user types

```python
import agent_trace
from agent_trace import traced_llm, traced_run, traced_tool

agent_trace.configure(service_name="support-agent", json_path="traces/run.jsonl")

@traced_tool
def search_policies(query: str) -> list[str]:
    ...

@traced_llm(provider="anthropic")
def ask_claude(messages, model="claude-opus-5-5", max_tokens=4096):
    return client.messages.create(model=model, max_tokens=max_tokens, messages=messages)

with traced_run("support agent"):
    answer = my_agent("Can I return a helmet I've worn once?")
```

```sh
agent-trace show traces/run.jsonl              # the run as a tree, with tokens, cost and errors
agent-trace html traces/run.jsonl -o run.html  # one self-contained page; open it in a browser
agent-trace prices                             # the price table, its date and its source
```

`configure()` is optional. If the application already registers an OpenTelemetry tracer provider
(Datadog, Honeycomb, a collector), agent-trace uses it and adds nothing.

## 4. Primers

Short notes on the ideas this project rests on, for anyone reading the code to learn from it.

### 4a. Agents and tool calling

You describe your functions to the model as JSON schemas. Instead of plain text, the model can
answer "call `get_order` with `{"order_id": "QB-1042"}`". Your code runs the function and sends the
result back in the next request. The model never runs anything itself; it only asks. An agent is
that exchange in a loop, usually about fifty lines of code. Every pass through the loop is one
model call and zero or more tool calls, and that is exactly the structure a trace should show.

### 4b. Traces and spans

A **span** is one unit of work: a name, a start time, an end time, a status (ok or error), a kind,
and attributes (key/value pairs such as `gen_ai.request.model = "claude-opus-5-5"`). It can also
carry **events**, timestamped notes such as an exception.

A **trace** is a tree of spans for one whole operation. Every span in it shares a 16-byte **trace
id**; each span has its own 8-byte **span id** and points at its **parent's** span id. The root has
no parent. For an agent run, the run is the root, and each model call and tool call is a child.
Drawn as a waterfall, it shows at once that step three took eight seconds and was retried twice.

The current span travels in a **context**: Python `contextvars`, which follow the code through
function calls, threads you start with the context copied, and asyncio tasks. Starting a span makes
it current; a span started inside it becomes its child. That is why a decorator is enough: a
decorated tool called inside a decorated run nests under it with no ids passed by hand.

The **span kind** says where the work happened: `CLIENT` for a call out to another service (a model
API), `INTERNAL` for work inside the process (a tool, the agent loop).

### 4c. OpenTelemetry and OTLP

OpenTelemetry is the vendor-neutral standard for producing traces, metrics and logs. Its Python
**API** (`opentelemetry-api`) is what instrumentation calls; it does nothing until an application
installs the **SDK** (`opentelemetry-sdk`), which records spans and hands finished ones to **span
processors** and **exporters**. A *simple* processor exports each span as it ends (handy in tests);
a *batch* processor queues them and exports in the background (what production uses).

**OTLP** is the wire protocol between an exporter and a backend: protobuf over gRPC or HTTP, or the
same messages as JSON over HTTP. A request is `resourceSpans → scopeSpans → spans`: the
**resource** says which service produced the spans (`service.name`), the **scope** says which
library did. The OpenTelemetry Collector's file exporter writes exactly these JSON messages, one per
line, and agent-trace's file exporter writes the same format, so a file from either can be opened by
the viewer or sent to any OTLP/HTTP endpoint with `curl`.

### 4d. GenAI semantic conventions

**Semantic conventions** are agreed attribute names, so `gen_ai.usage.input_tokens` means the same
thing in every library and a dashboard built for one works for all. The GenAI conventions define,
among others:

- an **inference span** for a model call: name `{operation} {model}` (e.g. `chat claude-opus-5-5`),
  kind `CLIENT`, with the provider, the requested and responding model, finish reasons and token
  usage;
- an **execute-tool span**: `execute_tool {tool name}`, `INTERNAL`;
- an **invoke-agent span** for an agent run inside the process: `invoke_agent {agent name}`,
  `INTERNAL`, or `invoke_workflow` when the code, not the model, drives the steps;
- a **retrieval span** for a search over documents: `retrieval`, `INTERNAL`.

What I checked on 3 December 2026: the GenAI conventions **moved** out of the main
semantic-conventions repository into
[open-telemetry/semantic-conventions-genai](https://github.com/open-telemetry/semantic-conventions-genai),
whose first release, **v0.1.0, came out on 21 November 2026**. The old pages on opentelemetry.io now
only say "moved". v0.1.0 renamed things that older material still uses: `cache_creation` became
`cache_write`, `gen_ai.system` is now `gen_ai.provider.name`, the workflow span merged into
`invoke_agent`, and content attributes must be structured values, not JSON strings.

**Every one of the 85 `gen_ai.*` attributes in v0.1.0 has status Development** (what used to be
called experimental), as does every GenAI span. Only the general attributes agent-trace borrows
(`error.type`, `server.address`, `server.port`) are Stable. So the names below can still change, and
the README says so. The Python package `opentelemetry-semantic-conventions` (0.66b3, the latest)
lags behind v0.1.0: it still has `gen_ai.usage.cache_creation.input_tokens` and has no
`gen_ai.request.reasoning.level`. agent-trace therefore writes its names out in one module,
`attributes.py`, and a test checks each `gen_ai.*` name against a snapshot of the v0.1.0 registry
(`tests/data/genai-semconv-v0.1.0.txt`).

### 4e. Sampling

Recording every span of every request costs memory, CPU and backend storage, so busy systems keep
a sample. **Head sampling** decides when the trace starts: `TraceIdRatioBased(0.1)` keeps a trace
when its random trace id falls in the lowest 10%, and `ParentBased` makes every child follow its
parent's decision, so a trace is kept or dropped whole, never in pieces. A span that is sampled out
is a non-recording span: the code runs, nothing is stored or exported, and it costs very little
(measured in section 5i). **Tail sampling** decides after the trace is finished (for example "keep
all traces with an error, and 10% of the rest"); it needs all of a trace's spans in one place, so it
belongs in a collector, not in a library. `configure(sample_ratio=...)` sets head sampling and
defaults to 1.0, since an agent run is worth keeping whole while you debug it.

### 4f. Redaction and content capture

Prompts, model outputs and tool arguments routinely contain personal data and secrets: a customer's
email, an order address, an API key pasted into a chat. Tracing sends spans to a backend that keeps
them under its own access and retention rules. So:

1. **Content is off by default.** Spans carry metadata (model, tokens, cost, timings, tool names,
   errors), never the text. This is also what the conventions require: content attributes are
   Opt-In, and the setting `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` defaults to `NO_CONTENT`.
   agent-trace reads that variable (`SPAN_ONLY` or `SPAN_AND_EVENT` turn span content on) or
   `configure(capture_content=True)`.
2. **When content is on, it is redacted first.** Strings are scanned for known secret and personal
   data shapes (API keys, tokens, private keys, passwords in URLs, emails, phone numbers, card
   numbers that pass the Luhn check, IBANs) and each match becomes `[REDACTED:kind]`. Long strings
   are cut to a limit. Turning redaction off needs a second, explicit setting.
3. **Exception messages are always redacted**, content on or off, because an error like "invalid
   key sk-…" is recorded on the span whether or not prompts are.

Pattern redaction has a hard limit, and the README says it plainly: it can only find what has a
shape. A name, an address or "my password is tulip" in a sentence has none. That is why content is
off by default, and why the redaction measurement includes kinds no pattern can catch.

### 4g. Cost from tokens

Claude bills per million tokens, with different prices for input, output, cache writes and cache
reads. The Messages API's `usage` reports `input_tokens` (excluding cache), `output_tokens`,
`cache_read_input_tokens` and `cache_creation_input_tokens` (split into 5-minute and 1-hour writes
in `cache_creation`). Cost is the sum of each count times its price. The conventions' total
`gen_ai.usage.input_tokens` *includes* cache reads and writes, so for Anthropic it is the sum of the
three input counts, and the cache counts are reported beside it as parts of it.

### 4h. Measuring overhead

A decorator runs on every call, so its cost must be known. The way to measure something that takes
microseconds is to call it many times in a tight loop, time the loop with `time.perf_counter_ns`,
repeat the whole loop several times and keep the median (the median ignores the run where the
machine did something else), then subtract the same loop over the undecorated function.

## 5. Decisions made on Thursday

### 5a. Spans and attribute names

All names come from GenAI semantic conventions v0.1.0, except the `agent_trace.*` ones, for which
no standard exists. The README carries this table.

| Span | Name | Kind | Attributes |
|---|---|---|---|
| a run | `invoke_agent {name}` or `invoke_workflow {name}` | INTERNAL | `gen_ai.operation.name`, `gen_ai.agent.name`, `gen_ai.agent.description`, `gen_ai.conversation.id`; at the end `gen_ai.usage.input_tokens` and `gen_ai.usage.output_tokens` (agent runs only, as the conventions say), `agent_trace.cost.usd`, `agent_trace.llm.calls`, `agent_trace.tool.calls` |
| a model call (`@traced_llm`) | `chat {model}` | CLIENT | `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.request.max_tokens`, `.temperature`, `.top_p`, `.top_k`, `.stop_sequences`, `.reasoning.level` (Claude's `output_config.effort`), `.stream`; `gen_ai.response.model`, `.id`, `.finish_reasons`; `gen_ai.usage.input_tokens`, `.output_tokens`, `.cache_read.input_tokens`, `.cache_write.input_tokens`; `agent_trace.cost.usd`, `agent_trace.attempt`. Opt-in: `gen_ai.system_instructions`, `gen_ai.input.messages`, `gen_ai.output.messages` |
| a tool call (`@traced_tool`) | `execute_tool {name}` | INTERNAL | `gen_ai.operation.name`, `gen_ai.tool.name`, `gen_ai.tool.type`, `gen_ai.tool.description`, `gen_ai.tool.call.id`, `agent_trace.attempt`. Opt-in: `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result` |
| a search (`@traced_retrieval`) | `retrieval` | INTERNAL | `gen_ai.operation.name`, `gen_ai.retrieval.top_k`, `agent_trace.retrieval.returned`. Opt-in: `gen_ai.retrieval.query.text`, `gen_ai.retrieval.documents` |
| any other step (`traced_step`) | your name | INTERNAL | none of its own |
| any span that fails | | | status ERROR, `error.type`, an `exception` event with the type and the redacted message and stack |

- `error.type` is the provider's HTTP status when the exception carries one (`status_code` or
  `status`, e.g. `529`), otherwise the exception's qualified class name. This is the documented list
  of errors the conventions ask instrumentations to publish.
- `gen_ai.conversation.id` is set only when the caller gives one: the conventions forbid inventing
  one from a trace id or a hash.
- Content attributes are structured values (lists and maps), as v0.1.0 requires. OpenTelemetry's
  Python SDK 1.45 accepts them; I checked before deciding.

### 5b. Redaction is on by default, and what it covers

As in 4f: content off by default; `capture_content=True` (or the environment variable) turns it on;
redaction is on whenever content is; `redact=False` is a separate, explicit choice. Patterns, each
with a test that it fires and a test that it stays quiet:

| kind | shape |
|---|---|
| `anthropic_key`, `openai_key` | `sk-ant-…`, `sk-…` / `sk-proj-…` followed by a long token |
| `aws_access_key` | `AKIA`/`ASIA` + 16 capitals and digits |
| `github_token`, `slack_token` | `ghp_`/`gho_`/`ghs_`/`github_pat_…`, `xox[abpr]-…` |
| `jwt` | three base64url parts starting `eyJ` |
| `private_key` | a `-----BEGIN … PRIVATE KEY-----` block |
| `bearer` | `Bearer` followed by a token |
| `url_password` | `scheme://user:password@host` (the password only) |
| `secret_assignment` | `password=`, `api_key:`, `secret=`, `token=` and the like, followed by a value |
| `email` | an address with a dot in the domain |
| `phone` | international `+` numbers and UK numbers |
| `card` | 13 to 19 digits, spaces or dashes allowed, **that pass the Luhn check** (so order numbers don't match) |
| `iban` | country code, two check digits, and a body **whose mod-97 checksum holds** |

Strings longer than `max_content_chars` (default 4,000) are cut, with the cut marked. Redaction runs
on every string inside the structured value, keys included.

### 5c. The Claude SDK traces itself now

The Anthropic Python SDK 2.x emits its own `anthropic.messages.create` span (kind CLIENT) for every
call, with `gen_ai.operation.name = chat`, the model, effort and token usage, whenever a tracer
provider is registered. I confirmed it on 2.16.0 through a mock transport. That changes how
agent-trace should be used with Claude, and the README has to say so:

- **Decorating a function that calls the SDK with `@traced_llm`** gives two inference spans per
  call, agent-trace's `chat …` with the SDK's span inside it. Either create the client with
  `open_telemetry=False` (the SDK's documented switch for when another library traces it), or skip
  `@traced_llm` for Claude and let the SDK's span be the inference span.
- **Totals never count a call twice.** The viewer and `agent-trace show` add up tokens and cost only
  from inference spans with no inference span above them: a nested one is the same call seen from a
  lower layer. The conventions themselves warn against summing `gen_ai.usage.*` over every span.
- **The SDK's own spans get a cost too.** `configure()` wraps its exporters so any finished
  inference span with usage and a known model, whoever made it, gets `agent_trace.cost.usd` on the
  way out, unless it already has one.

The SDK's built-in retries are invisible to a decorator (they happen inside one call), so the
examples set `max_retries=0` and retry in their own loop, which makes each attempt a span.

### 5d. Cost

`cost.py` holds one price table, in USD per million tokens, copied on 3 December 2026 from
platform.claude.com/docs/en/about-claude/pricing. The input and output prices match the model table
in the `claude-api` skill (cached 3 November 2026); the cache prices and Haiku 5.5's long-prompt
prices come from the pricing page. Rules:

- cost = input × input price + cache reads × cache-read price + 5-minute cache writes × 5m price +
  1-hour cache writes × 1h price + output × output price. When the split of cache writes isn't
  known, they are priced as 5-minute writes, and the span says so (`agent_trace.cost.assumed`).
- Cache reads cost 0.025× input on Fable 5.2 and 5.1, 0.05× on Opus 5.5 and Sonnet 5.5, 0.1×
  elsewhere: written as prices, not multipliers, so the table reads like the page.
- Claude Haiku 5.5 is priced by prompt length: over 100,000 input tokens (cache included), every
  price in the request is the higher one.
- The responding model is priced when known (a server-side fallback can answer with another model),
  otherwise the requested one. A date suffix (`-20261101`) is stripped; anything else unknown gets
  **no cost**, never a guess, and `agent-trace show` prints "no price" for it.
- Money is `Decimal` inside; the span attribute is a float in dollars.
- Other models are priced by passing a table: `configure(prices={"sim-frontier": ...})`. The
  llm-router example passes its config's own made-up prices.

### 5e. Retries are sibling spans

Each attempt is its own call of the decorated function, so its own span, under the same parent.
`agent_trace.attempt` numbers the calls to the same model (or the same tool) under the same parent:
1, 2, 3. The viewer marks a span with attempt > 1 whose previous attempt failed as a retry. This is a
count, not a guess about intent: calling the same tool twice on purpose also counts up, and the
viewer only says "retry" when the earlier attempt failed.

### 5f. Export

- **JSON file**: `JsonLinesSpanExporter` appends one OTLP/JSON `ExportTraceServiceRequest` per
  export batch to a file, the format of the Collector's file exporter. Trace and span ids are hex,
  times are nanosecond strings, attribute values typed (`stringValue`, `intValue` as a string, and
  so on), as the OTLP/JSON spec says. Append-only, so a crash loses at most the last batch.
- **OTLP/HTTP**: the official `opentelemetry-exporter-otlp-proto-http` exporter, an optional extra
  (`pip install "agent-trace[otlp]"`) so the base install stays small. `configure(otlp_endpoint=...)`
  or the standard `OTEL_EXPORTER_OTLP_ENDPOINT`.
- `configure()` builds a tracer provider with `service.name`, the sampler, a batch processor per
  exporter (each wrapped to add costs), and registers it globally so the SDK's spans land in the same
  place. It returns a handle with `force_flush()` and `shutdown()`.

### 5g. The viewer

Plain HTML, CSS and JavaScript, no build step and no network: `model.js` turns OTLP/JSON into
traces (no DOM, so it is testable in Node with vitest), `app.js` draws them. It shows each trace's
totals (duration, model calls, tool calls, tokens, cost, errors, retries), a waterfall of spans
indented by depth and coloured by kind, a details panel with every attribute and event, and filters
by kind, errors only and text. `agent-trace html` writes one self-contained page with the viewer and
the data inlined, so it opens from disk with a double click; the bare `viewer/index.html` also opens
a file you pick or drop. The file never leaves the browser.

### 5h. Instrumenting llm-router and grounded

Both have seams that take their parts as arguments, so they can be traced from outside **without
changing their code**:

- **llm-router**: its `Router` takes a mapping of providers. The example wraps each in a provider
  whose `complete` is `@traced_llm`, wraps `Router.complete` in `traced_run(kind="workflow")`, and
  runs the demo's "resilient" policy on simulated providers (no key, no network): one model down
  with 503s (retried once), one with a revoked key (401, skipped), one that answers. The trace shows
  the fallback chain as four sibling spans with their attempt numbers, errors and costs from the
  router's own made-up prices.
- **grounded**: `ask_events()` takes a `Components` bundle. The example uses its in-memory store,
  hashing embedder and overlap checker (its own test stand-ins), wraps the store's search as
  `@traced_retrieval`, the answer model's stream as `@traced_llm` (a generator: the span lasts until
  the stream ends), and the verifier as a step. It asks three questions: one answered by its real
  `ClaudeAnswerer` through the real SDK over a mock transport replaying a streaming response written
  in the documented shape, one refused before any model call, one answered extractively.

The examples live in `examples/` here. They need the two projects installed (`pip install -e
../llm-router` and `-e ../grounded/api`, or from GitHub); a CI job installs them at pinned commits
and runs both examples. Nothing in those repos changes for this.

### 5i. What is measured, defined now

- **Overhead.** `eval/overhead.py` calls a no-op function decorated with `@traced_tool`, and a
  `@traced_llm` function returning a hand-made Claude `Message`, 20,000 times per round, 7 rounds,
  and reports the median nanoseconds per call minus the undecorated loop, for: no tracer provider at
  all; a provider sampling everything out; recording with a batch processor and the JSON file
  exporter; recording with a simple processor and the in-memory exporter; and the model call with
  content capture and redaction on. Machine, OS and Python version go in `eval/results/overhead.json`.
- **Redaction.** `eval/redaction_corpus.py` is written and committed **before the redactor**: about
  forty fake payloads (prompts, tool arguments, tool results, exception messages) seeded with fake
  secrets of the kinds in 5b, kinds no pattern can catch (a name, a street address, a password in a
  sentence), and look-alikes that must survive (git hashes, UUIDs, order numbers, dates, versions, a
  16-digit number that fails Luhn, prices). `eval/redaction.py` runs each through a real traced call
  with content capture on, exports it with the real exporter, and searches the exported file for
  every seeded value. **Caught** = not in the file; **missed** = in the file; **needlessly masked** =
  a look-alike not in the file. Reported per kind, misses included.
- The fake secrets are assembled from pieces at run time, are obviously fake (`FAKE`, `EXAMPLE`,
  Ofcom's drama phone ranges, `.example` addresses, Stripe's test card), and no real-format secret is
  written in the repository, so secret scanners have nothing to flag.

### 5j. The run that needs a key

`eval/live_run.py` runs the same support agent as the offline example against the real API: Claude
Opus 5.5 (the default model; `--model` changes it), effort medium, with the SDK's own spans left on
as well, so the run checks agent-trace's usage against the SDK's span for every call. It prints an
estimate first and sends nothing without `--yes`; it stops before any call that could pass
`--max-cost` (default $1.00). It uses server-side fallbacks (`fallbacks: "default"`), as the skill
advises for Opus 5.5, and handles a `refusal` stop reason. The README holds a marked placeholder
until it has run.

## 6. Modules

| Module | Job |
|---|---|
| `attributes.py` | every attribute name and operation name, with its source and status |
| `config.py` | the settings: content capture (and the environment variable), redaction, limits |
| `redact.py` | masking secrets and personal data in strings and structured values; truncation |
| `extract.py` | reading a call's request (from its arguments) and response (from its return value): Claude `Message`, OpenAI-style completions, llm-router's `Completion`, grounded's `Finished`, or an `LLMResponse` |
| `cost.py` | the price table and tokens-to-dollars |
| `instrument.py` | `traced_run`, `traced_llm`, `traced_tool`, `traced_retrieval`, `traced_step`, `tool_call_id`; sync, async and generator functions |
| `otlp_json.py` | OTLP/JSON as Pydantic models: spans to JSON lines and back |
| `export.py` | the JSON lines exporter, the cost-adding wrapper, `configure()` |
| `traces.py` | reading a trace file into runs, trees and totals, for the CLI |
| `page.py` | the self-contained viewer page |
| `cli.py` | `agent-trace show`, `html`, `prices`; arguments only |
| `testing.py` | `capture_spans()`, an in-memory exporter for your own tests |
| `viewer/` | `index.html`, `model.js`, `app.js`, `style.css` |

Dependencies: `opentelemetry-api`, `opentelemetry-sdk`, `pydantic`. Optional: the OTLP/HTTP
exporter. Development: pytest, ruff, mypy, `anthropic` (to test against its real types), and
vitest for the viewer's model.

## 7. Test plan

All tests use the in-memory span exporter, so no collector is needed, and no test calls a model.

| Area | Must work | Must not happen |
|---|---|---|
| Names | every `gen_ai.*` name is in the v0.1.0 registry snapshot | a name from before v0.1.0 (`gen_ai.system`, `cache_creation`) |
| Model calls | a span with the right name, kind and attributes from a real `anthropic.types.Message`, an OpenAI-style dict, llm-router's and grounded's shapes; async and streaming functions | the function's result or exception changed by tracing; a broken reader breaking the call |
| Tool calls | span name, attributes, call id; arguments and result only with content on | content recorded by default |
| Nesting | tools and model calls under the run; threads and asyncio tasks keep their parent | a span outliving its function; a generator's span leaking into its consumer's context |
| Errors | span closed, status ERROR, `error.type` from the status or the class, redacted exception event | an unredacted secret in an exception message |
| Retries | each attempt a sibling span, numbered | attempts merged into one span |
| Cost | every rule in 5d, by hand-worked examples | a cost for an unknown model |
| Redaction | each pattern fires; content off by default; the environment variable | look-alikes masked (hashes, UUIDs, order numbers, non-Luhn numbers) |
| Export | spans to OTLP/JSON lines and back unchanged; cost added on export; sampling ratio 0 exports nothing | a cost added twice |
| Totals | tokens and cost from outermost inference spans only | the SDK's nested span counted twice |
| Viewer | the example traces load into the JS model with the same totals as Python's | a script tag in a span breaking out of the page |
| Measurements | both scripts run in CI on a small round count | numbers in the README that a script didn't produce |

CI: ruff check, ruff format --check and mypy strict (examples and eval included), pytest on Python
3.12, 3.13 and 3.14, vitest for the viewer, and a job running the llm-router and grounded examples
against their pinned commits.

## 8. Build order

- **Thursday:** this plan; the skeleton and CI; attribute names; the redaction corpus; the redactor;
  cost; the decorators; the exporters and `configure()`; the trace reader and CLI; the viewer; the
  support agent example on recorded-shape responses; the llm-router and grounded examples; both
  measurements; `compose.yaml` with a collector and Jaeger; the live run script; the README with the
  measured numbers and a marked place for the live run.
- **Friday:** the live run with a key (estimate first); screenshots; publish; link the three repos.

*Thursday 3 December, as built:* everything on Thursday's list, and the screenshots. What changed
on the way, and why:

- **The viewer** also opens what Jaeger's query API returns (the same OTLP/JSON inside a `result`
  field), and a `#span=` link opens one span's details; both readers are held to one set of answers
  on the same files (`tests/data/expected.json`), Python against JavaScript.
- **`traced_step` as a decorator on a generator** ended its span before the first item; it now
  follows the generator to its end. `traced_run` refuses generators at decoration time and says to
  use it as a `with` block inside.
- **Redaction got a cheap check before each pattern** (an `@`, a `://`, a digit, a prefix like
  `sk-`) and skips strings shorter than anything it finds, after a profile showed 15 regular
  expressions over every string, keys included, were most of a traced call with content on. What it
  finds didn't change; the tests guard that.
- **The overhead benchmark** gives the batch processor a queue big enough for every span (it drops
  spans silently when the default 2,048 fills), times the export with the call, and adds a
  reference: a bare OpenTelemetry span with the same attributes, so the README can say how much of a
  span's cost is agent-trace's own.
- **The llm-router example** records the cap's decisions as events on the run (they happen before any
  model call, so no model-call span shows them), and a refused request fails the run with
  llm-router's own exception type.
- **`docker compose up`** was checked end to end: the support agent over OTLP/HTTP to the Collector,
  on to Jaeger (its v3 API returned the spans, costs included), and the Collector's file exporter
  read back by `agent-trace show`; a committed trace line POSTed to the Collector as it is was
  accepted. The Collector 0.165 calls the gRPC exporter `otlp_grpc` now; the config uses that.

*Measured on Thursday 3 December* (Intel i7-4980HQ from 2014, macOS 12.7, OpenTelemetry SDK 1.45.3):
a traced tool call, written to the JSON file, 136 µs on Python 3.12 and 121 µs on 3.14, against 123
and 109 µs for a bare OpenTelemetry span; a traced Claude call with usage and cost, written, 325 and
293 µs; with content on and redacted, 707 and 647 µs; sampled out, 8 and 9 µs; no tracing set up,
4 µs. Redaction, with content on: all 27 shaped fake secrets kept out, none of the 9 unshaped
caught, no look-alike masked; the control (redaction off) finds all 62 seeded values. The live run
estimates about 12 calls and $0.24 on Claude Opus 5.5 and was not run: it needs a key.

*Thursday evening, the live run* (18:40 PKT, with my key): 3 questions, 6 model calls, $0.0324.
agent-trace's tokens matched the SDK's own span on 6 of 6 calls. It took half the calls estimated
because Claude asked for both tools in one response when it needed two. The SDK's spans had
recorded the account's organization, workspace and request ids, so `live_run.py` now replaces them
before keeping the trace.

## 9. Risks

| Risk | What I'll do |
|---|---|
| The GenAI names change again (all Development) | One module holds them; the registry snapshot test shows what changed when it is updated; the README says which version |
| Double spans with the SDK's own tracing | Documented, and totals count outermost inference spans only, tested both ways |
| Overhead depends on the machine | Report the machine with the numbers; the script is one command for anyone to rerun |
| The redaction corpus is written by the same person as the patterns | Corpus committed first; kinds no pattern can catch are in it on purpose and reported as misses |
| Prices go stale | The date and source sit next to the table; `agent-trace prices` prints them; unknown models get no cost rather than a wrong one |
| One day is tight | Non-goals above; the viewer stays plain HTML; the live run waits for Friday |
