# agent-trace

[![ci](https://github.com/mohsinaliwork686-rgb/agent-trace/actions/workflows/ci.yml/badge.svg)](https://github.com/mohsinaliwork686-rgb/agent-trace/actions/workflows/ci.yml)
[![MIT licence](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
![Python 3.12 to 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)

**See what an agent actually did: every model call, tool call, retry and token on one timeline.**
agent-trace turns agent code into OpenTelemetry spans with a decorator or a `with` block, named by
the OpenTelemetry GenAI semantic conventions, with what each call cost. It writes them to a JSON
file that a bundled static viewer opens, or to any OTLP backend (Jaeger, Grafana, Datadog,
Langfuse). Prompts and outputs are **not** recorded unless you turn that on, and when you do, known
kinds of secrets are masked first.

**Results (measured 3 December 2026):**

- **A real run:** the support agent against Claude Opus 5.5 (effort medium), 3 questions: **6 model
  calls, $0.0324**, and the tokens agent-trace read from each response matched the Anthropic SDK's
  own span on **6 of 6** calls. Each model call took 1.5 to 4.2 s, so the 0.3 ms a traced call
  costs is about 0.02% of even the shortest. [Details](#a-real-run-against-claude).
- **Overhead:** on a 2014 laptop CPU (Intel i7-4980HQ), a traced tool call costs **0.12 to 0.14
  ms** and a traced Claude call, with its tokens and cost read and the span written to the trace
  file, **0.29 to 0.32 ms** (Python 3.14 and 3.12): about 0.03% of a one-second model call. A bare
  OpenTelemetry span with the same attributes costs 0.11 to 0.12 ms on the same machine, so
  agent-trace's own share of a tool span is 12 to 13 µs. A traced call whose trace is sampled out
  costs 9 µs; with no tracing set up at all, 4 µs. [Details](#overhead).
- **Redaction:** with content capture on, all **27 of 27** fake secrets that have a shape (API
  keys, tokens, a private key, passwords in URLs and config, emails, phone numbers, cards, IBANs)
  were kept out of the exported trace, and none of 26 harmless look-alikes (UUIDs, git hashes,
  order numbers, a 16-digit number that fails the card checksum) was masked. **None of the 9**
  without a shape was caught: names, street addresses, postcodes, a date of birth, a password said
  in a sentence. That is why content is off by default. [Details](#redaction).
- **The other projects, traced:** [llm-router](https://github.com/mohsinaliwork686-rgb/llm-router)'s
  fallback chain and [grounded](https://github.com/mohsinaliwork686-rgb/grounded)'s question
  pipeline, from outside, with no change to either ([examples](#the-examples)).

![The agent-trace viewer on the real run's first question: 2 model calls to claude-opus-5-5 of 4.12
and 3.63 seconds, each with the Anthropic SDK's own span nested inside and marked "nested", the
two tools between them taking under a millisecond, 1,606 tokens in and 298 out, $0.0124, and the
first call's attributes open](docs/images/viewer-live-run.png)

*The bundled viewer on the real run's trace. The offline example, with a 529 retried and a tool that
fails, is [here](docs/images/viewer-support-agent.png); the viewer also works [at phone
width](docs/images/viewer-phone.png) and [in dark mode](docs/images/viewer-dark.png).*

Python, the OpenTelemetry SDK, Pydantic, the OTLP/HTTP exporter, and a plain HTML and JavaScript
viewer with no build step.

## The problem

An agent is a loop: ask a model, run the tool it asks for, hand back the result, repeat until it
answers. A five-step run is five model calls and a handful of tool calls, each with its own
arguments, result, tokens, cost and time, plus any retries. When the answer is wrong or the bill is
high, the question is always *which step*, and print statements don't say: they're a wall of text
with no structure, no timings and no totals.

Tracing answers it, and OpenTelemetry is the standard way to do it. But wiring spans by hand for
every model and tool call is tedious, the attribute names for AI calls are new and still changing,
nothing in OpenTelemetry knows what a call cost, and the obvious way to make traces useful (record
the prompts) is the obvious way to leak customer data into a tracing backend.

## What it does

```python
import agent_trace
from agent_trace import tool_call_id, traced_llm, traced_run, traced_tool

agent_trace.configure(service_name="support-agent", json_path="traces/run.jsonl")

@traced_tool
def get_order(order_id: str) -> dict: ...

@traced_llm(provider="anthropic")
def ask_claude(client, *, model, max_tokens, system, messages, tools, output_config):
    return client.messages.create(model=model, max_tokens=max_tokens, system=system,
                                  messages=messages, tools=tools, output_config=output_config)

with traced_run("support agent"):
    ...                      # the usual loop: each model call and tool call is a span in the run
    with tool_call_id(block.id):
        get_order(**block.input)
```

```console
$ agent-trace show examples/traces/support-agent.jsonl
trace 2e823933093f  support-agent  2026-12-03 12:46:08 UTC  0.15 s
  model calls 4 (1 retry)   tool calls 2   tokens 4,741 in / 348 out   cost $0.0259   errors 1

invoke_agent support agent                                    0.15 s  $0.0259
├─ chat claude-opus-5-5                                      34.3 ms  x 529
├─ chat claude-opus-5-5                                      57.8 ms  retry 2  1,342 in / 118 out  $0.0077
├─ execute_tool get_order                                     0.3 ms
├─ chat claude-opus-5-5                                       4.1 ms  1,561 in / 74 out  $0.0077
├─ execute_tool search_policies                               0.2 ms
└─ chat claude-opus-5-5                                       2.3 ms  1,838 in / 156 out  $0.0105
```

- **`traced_run`** makes the root span of a run (`invoke_agent {name}`, or `invoke_workflow` when
  code drives the steps). At the end it carries the run's tokens, cost, and model and tool call
  counts, nested runs included.
- **`@traced_llm`** makes each call a model-call span (`chat {model}`, kind CLIENT). The request
  is read from the call's arguments (`model`, `max_tokens`, `temperature`, `output_config.effort`,
  `messages`, `system`) and the response from what it returns: a Claude `Message` (SDK object or
  JSON), an OpenAI-style completion, anything with `usage.input_tokens`, or an `LLMResponse` you
  build. Plain, `async`, generator and async generator functions all work; a streaming function's
  span lasts until the stream ends, and a stream closed early is marked `interrupted`.
- **`@traced_tool`** (`execute_tool {name}`), **`@traced_retrieval`** (`retrieval`, with top k
  and how many came back) and **`traced_step`** (anything else) for the rest of the loop.
- **Cost on every model call**, from a dated table of Claude's prices (`agent-trace prices`), with
  cache reads, 5-minute and 1-hour cache writes and Claude Haiku 5.5's long-prompt prices. A model
  that isn't in the table gets no cost rather than a guess; add your own models with
  `configure(prices=...)`.
- **Retries are sibling spans**, numbered by `agent_trace.attempt`; the viewer and `show` mark a
  retry when the attempt before it failed.
- **Errors** close the span with status ERROR, an `error.type` (the provider's HTTP status when
  there is one, else the exception class) and an exception event whose message and stack trace are
  redacted, content capture or not.
- **Exports** to a JSON lines file in OTLP/JSON, the format the OpenTelemetry Collector's file
  exporter writes, so a file from either opens in the viewer and can be POSTed to any collector; and
  over OTLP/HTTP (`pip install "agent-trace[otlp]"`) to any backend.
- **The viewer** is four static files: totals per trace, a waterfall of spans by kind, filters, and
  every attribute and event of a span, with `#span=` links to one. `agent-trace html trace.jsonl`
  writes one self-contained page; the file never leaves your browser. It also opens a trace
  downloaded from Jaeger's query API, which is the same OTLP/JSON in a wrapper.
- **`agent_trace.testing.capture_spans()`** collects spans in memory for your own tests, with no
  collector.

## Try it

```sh
git clone https://github.com/mohsinaliwork686-rgb/agent-trace && cd agent-trace
python3 -m venv .venv && . .venv/bin/activate && pip install -e ".[dev,otlp]"
python examples/support_agent.py --capture-content   # a Claude tool-use agent, offline
agent-trace show examples/traces/support-agent.jsonl
agent-trace html examples/traces/support-agent.jsonl && open examples/traces/support-agent.html
```

The support agent runs the real Anthropic SDK against a mock transport that plays back responses
written by hand in the documented Messages API shape, so it needs no key and no network. Its first
call gets a 529 "overloaded" on purpose, and one tool call fails on purpose.

To send the spans to a real backend, `docker compose up -d` starts an OpenTelemetry Collector and
Jaeger, listening on this machine only. Then:

```sh
OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 python examples/support_agent.py
open http://127.0.0.1:16686                  # Jaeger, service "support-agent"
agent-trace show traces/collector.jsonl      # what the Collector's own file exporter wrote
docker compose down
```

## The names it uses

All from the OpenTelemetry GenAI semantic conventions **v0.1.0** (21 November 2026), which moved
out of the main semantic-conventions repository into
[semantic-conventions-genai](https://github.com/open-telemetry/semantic-conventions-genai) this
autumn. **Every `gen_ai.*` attribute there has status Development**, so they can still change;
`attributes.py` is the one file to edit when they do, and a test checks each name against a snapshot
of the v0.1.0 registry. `error.type` and `exception.*` are Stable. The `agent_trace.*` names are
this library's own: the conventions have no cost or attempt attribute.

| Span | Name | Attributes |
|---|---|---|
| a run | `invoke_agent {name}` / `invoke_workflow {name}` | `gen_ai.operation.name`, `gen_ai.agent.name`, `gen_ai.agent.description`, `gen_ai.conversation.id` (only if you give one); at the end `gen_ai.usage.input_tokens` and `.output_tokens` (agent runs only), `agent_trace.cost.usd`, `agent_trace.llm.calls`, `agent_trace.tool.calls` |
| a model call | `chat {model}`, CLIENT | `gen_ai.provider.name`, `gen_ai.request.model`, `.max_tokens`, `.temperature`, `.top_p`, `.top_k`, `.stop_sequences`, `.reasoning.level`, `.stream`; `gen_ai.response.model`, `.id`, `.finish_reasons`; `gen_ai.usage.input_tokens` (cache included), `.output_tokens`, `.cache_read.input_tokens`, `.cache_write.input_tokens`; `agent_trace.cost.usd`, `agent_trace.attempt`. Opt-in: `gen_ai.system_instructions`, `gen_ai.input.messages`, `gen_ai.output.messages` |
| a tool call | `execute_tool {name}` | `gen_ai.tool.name`, `.type`, `.description`, `.call.id`; `agent_trace.attempt`. Opt-in: `gen_ai.tool.call.arguments`, `.call.result` |
| a search | `retrieval` | `gen_ai.retrieval.top_k`, `agent_trace.retrieval.returned`. Opt-in: `gen_ai.retrieval.query.text`, `.documents` |
| any failure | | status ERROR, `error.type`, an `exception` event (redacted) |

Content attributes are structured values, as v0.1.0 requires, not JSON strings. The Python package
`opentelemetry-semantic-conventions` (0.66b3) predates v0.1.0 (it still spells cache writes
`cache_creation`), so agent-trace doesn't take its names from there.

## Privacy: content is off by default

Prompts, model outputs, tool arguments and tool results routinely hold personal data, and tracing
sends them to a backend with its own access and retention rules. So spans carry metadata only
(models, tokens, costs, timings, tool names, errors) unless you turn content on, with
`configure(capture_content=True)` or the conventions' own switch,
`OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT=SPAN_ONLY`. When it is on, every string goes through the
redactor first, keys included: API keys and tokens (Anthropic, OpenAI, AWS, GitHub, Slack), JWTs,
private keys, bearer tokens, passwords in URLs and `password=`-style settings, values under keys
like `api_key` or `Authorization`, emails, phone numbers, card numbers that pass the Luhn check and
IBANs whose checksum holds. Each becomes `[REDACTED:kind]`, and the span counts how many in
`agent_trace.redactions`. Turning redaction off is a second, separate setting.

Exception messages are always redacted, since they're recorded with content on or off.

## With the Claude SDK's own tracing

The Anthropic Python SDK 2.x traces its own calls: with a tracer provider registered, each request
is an `anthropic.messages.create` span with the conventions' token usage. Two ways to use it with
agent-trace:

- **Decorate your call with `@traced_llm` and create the client with `open_telemetry=False`**, as
  the examples do. One span per call, with its cost, and your retries visible as siblings (set
  `max_retries=0` too, or the SDK retries inside one span).
- **Or leave the SDK's spans on and don't decorate the call.** `configure()` wraps its exporters so
  the SDK's spans get `agent_trace.cost.usd` on the way out as well.

If you do both, each call shows twice, the SDK's span inside agent-trace's. The totals in the viewer
and in `agent-trace show` count only the outermost model-call span, so nothing is counted twice
there; a backend summing every `gen_ai.usage.*` would. The live run below does this on purpose, to
check the two agree on every call.

## The examples

Each writes a trace to `examples/traces/`, committed so the viewer has something to open.

- **`examples/support_agent.py`**: a Claude Opus 5.5 tool-use agent for a made-up bike shop, with
  server-side fallbacks on and effort medium, over hand-written responses: a 529 and its retry, two
  tools, a tool that fails and a model that recovers. With `--capture-content` the customer's email
  in the order lookup comes out `[REDACTED:email]` everywhere it appears; her name does not.
- **`examples/llm_router_trace.py`**: [llm-router](https://github.com/mohsinaliwork686-rgb/llm-router)
  takes its provider adapters as a mapping, so the example wraps each adapter's `complete` in
  `@traced_llm` and runs llm-router's demo on its simulated providers. The trace shows `frontier`
  failing with 503 twice (a retry), `backup` failing with 401 (skipped, no retry) and `budget`
  answering, each attempt priced at the router's own made-up rates; then a request where the daily
  cap makes the router skip `premium` for `budget`, and one it refuses outright. Those cap decisions
  happen before any model call, so the example adds them to the run as events.
- **`examples/grounded_trace.py`**: [grounded](https://github.com/mohsinaliwork686-rgb/grounded)
  takes its parts as a `Components` bundle, so the example wraps its embedder, store, answer model
  and sentence checker. One question is answered by grounded's real `ClaudeAnswerer` through the
  real SDK's streaming parser, over a mock transport replaying server-sent events written in the
  documented shape (its citation is checked and comes back supported); one is refused before any
  model call; one is answered extractively, with no model.

```sh
pip install -e ../llm-router -e ../grounded/api    # or from GitHub; CI installs pinned commits
python examples/llm_router_trace.py && agent-trace show examples/traces/llm-router.jsonl
python examples/grounded_trace.py && agent-trace show examples/traces/grounded.jsonl
```

## What the measurements found

### Overhead

`python eval/overhead.py` calls each function 20,000 times a round, 7 rounds, keeps the median
round, and subtracts the same loop over the undecorated function. A recorded span is timed with its
export (`force_flush()`, so every span is encoded and written): the whole cost of a span, whichever
thread pays it. The results, with the machine, are in `eval/results/overhead-py3.12.json` and
`overhead-py3.14.json`.

Intel Core i7-4980HQ (2014), macOS 12.7, OpenTelemetry SDK 1.45.3, added per call:

| scenario | Python 3.12 | Python 3.14 |
|---|---:|---:|
| tool call, no tracing set up (OpenTelemetry's no-op API) | 4 µs | 4 µs |
| tool call, trace sampled out | 8 µs | 9 µs |
| tool call, recorded and written to the JSON file | 136 µs | 121 µs |
| reference: a bare OpenTelemetry span with the same attributes, same exporter | 123 µs | 109 µs |
| tool call, recorded, kept in memory (no export) | 57 µs | 48 µs |
| Claude call, usage, cost and model read, written to the JSON file | 325 µs | 293 µs |
| Claude call with content on and redacted, written | 707 µs | 647 µs |

Most of a span's cost is OpenTelemetry's own, and all of it is small next to what it measures: a
model call takes hundreds of milliseconds to seconds. Content capture costs most, and that is mostly
redaction, a scan of every string with 15 patterns, each skipped when a cheap check (an `@`, a
`://`, a digit) says it can't match.

### Redaction

`python eval/redaction.py` sends 27 payloads seeded with 62 values through real traced calls,
each in the place it belongs (a prompt, a system prompt, an answer, tool arguments, a tool result,
an exception message), exports them with the real exporter, and searches the decoded file for every
seeded value. The payloads were written and committed before the redactor
(`eval/redaction_corpus.py`). Every secret in them is fake and is assembled from pieces when the
script runs, so no real-format secret is in this repository.

| setting | shaped secrets kept out | unshaped secrets kept out | look-alikes still readable |
|---|---:|---:|---:|
| content off (the default) | 27 / 27 | 9 / 9 | 2 / 26 (only exception messages are recorded) |
| **content on, redaction on** | **27 / 27** | **0 / 9** | **26 / 26** |
| content on, redaction off (the control) | 0 / 27 | 0 / 9 | 26 / 26 |

The control finds every seeded value, so the search works and the other rows mean what they say.
The 9 misses are 3 names, 2 street addresses, 2 postcodes, a date of birth and "the shared password
for the workshop tablet is tulip garden".

## A real run against Claude

`eval/live_run.py` ran the support agent from `examples/support_agent.py`, unchanged, against the
Claude API on 3 December 2026 at 18:40 PKT: Claude Opus 5.5 at effort medium with server-side
fallbacks, three questions, the Anthropic SDK's own spans left on beside agent-trace's, and content
capture off (the default), so the trace holds metadata only. The trace is
`examples/traces/live-run.jsonl` and the numbers are in `eval/results/live-run.json`.

| question | model calls | tools | took | tokens in / out | cost |
|---|---:|---|---:|---:|---:|
| Can I return the helmet from order QB-1042? I've worn it once. | 2 | `get_order`, `search_policies` | 7.74 s | 1,606 / 298 | $0.0124 |
| Where is my order QB-7777? | 2 | `get_order` (no such order, on purpose) | 4.14 s | 1,285 / 169 | $0.0085 |
| Are carbon frames covered by the warranty, and for how long? | 2 | `search_policies` | 6.05 s | 1,353 / 306 | $0.0115 |
| **all three** | **6** | | | **4,244 / 773** | **$0.0324** |

- **agent-trace and the SDK agree.** On every one of the 6 calls, the input and output tokens on
  agent-trace's `chat` span equal those on the SDK's own `anthropic.messages.create` span inside it,
  and the cost agent-trace put on the trace, $0.032436, equals the cost worked out from each
  response's `usage`. The viewer and `agent-trace show` counted each call once, not twice.
- **The answers were right** by the shop's made-up policies: the worn helmet can't be refunded, with
  the safety reason and the exception for a faulty one; QB-7777 doesn't exist, so it asked for the
  number again; carbon frames are covered for 5 years. The full answers are in the results file.
- **The model is the whole timeline.** Each model call took 1.5 to 4.2 s and each tool under a
  millisecond, so a traced call's 0.3 ms is lost in it. The one error is the order that doesn't
  exist, on purpose, and there were no retries this time.
- **6 calls, not the 12 estimated, and $0.03, not $0.24.** The estimate assumed four calls a
  question, tools asked for one at a time, and about 600 output tokens a call. Claude asked for both
  tools in one response when the first question needed two, and needed one for the others, so every
  question took two calls: one to ask for tools, one to answer. The calls were smaller too: 606 to
  978 input tokens (the estimate counts three characters a token and adds overhead, to err high) and
  53 to 251 output tokens.
- **The account's identifiers were removed.** The SDK's spans record the organization id, the
  workspace id and each request's id from the API's response headers. `live_run.py` now replaces
  them with `[removed before publishing]` before it keeps the trace (18 values here); nothing else
  in the trace changed.

To run it yourself (it costs money and prints an estimate first):

```sh
read -s ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY
python eval/live_run.py          # the estimate; nothing is sent
python eval/live_run.py --yes    # 3 questions to Claude Opus 5.5; stops before passing $1.00
```

## What broke

- **The GenAI conventions moved while I was reading them.** opentelemetry.io's GenAI pages now just
  say "moved"; the new repository's first release came out twelve days earlier and renamed
  attributes that older posts and the Python package still use (`cache_creation` is now
  `cache_write`). So the names are written out in one file and tested against that release's own
  registry.
- **The Claude SDK started tracing itself.** Wrapping a Claude call in `@traced_llm` with the SDK's
  tracing on gives two model-call spans per call, and a backend summing token attributes over every
  span counts them twice. The totals here count the outermost span only, and this README says to
  turn one of the two off.
- **Generators leak context.** A decorator that keeps a span current across a `yield` makes the
  *caller's* spans its children, because a generator runs in its caller's context. The span is now
  current only while the generator body runs, and a test checks the caller's spans stay under the
  run.
- **A step decorating a generator ended at once.** `traced_step` as a decorator wrapped the call in
  a `with` block, which ends before the first item; it now follows the generator to its end, and
  `traced_run` refuses generators and says to use it as a `with` block inside.
- **The benchmark's first numbers were of dropped spans.** OpenTelemetry's batch processor drops
  spans silently when its queue (2,048) is full, and a tight loop of 20,000 calls fills it. The
  benchmark gives the queue room for every span and times the export too.
- **Redaction was most of the cost.** Every string ran 15 regular expressions, keys like `role`
  included: 0.53 ms a call in a quick run. A substring check before each pattern, and skipping
  strings too short to hold anything, brought it down without changing what it finds.
- **A cap refusal has no span.** llm-router refuses an over-budget model before calling it, so there
  is no model-call span to show it; the example records those decisions as events on the run.
- **The SDK's spans carried my account's identifiers.** The Anthropic SDK records the organization
  id, the workspace id and each request id from the API's response headers on its own spans: fine
  in a private backend, not in a public repository. agent-trace's redaction is for content and
  doesn't touch another library's metadata, so the live run now replaces those three before it
  keeps the trace, and a test checks it.
- **The live run's estimate was seven times too high**, because it assumed tools asked for one at
  a time and Claude asked for two at once ([above](#a-real-run-against-claude)). It was meant to
  err high, and it did.
- **The headless browser lied about phone width.** Chrome's headless window has a minimum width
  near 500px, so a "420px" screenshot was a cropped 500px layout. The phone check now uses a 390px
  frame, measured: no element wider than the screen.

## Configuration

| `configure(...)` | Default | |
|---|---|---|
| `service_name` | `agent-trace` | `service.name` on every span |
| `json_path` | none | write OTLP/JSON lines here |
| `otlp_endpoint`, or `OTEL_EXPORTER_OTLP_ENDPOINT` | none | send OTLP/HTTP to this collector (`/v1/traces` is added) |
| `capture_content`, or `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` | off | record prompts, outputs and tool data; `SPAN_ONLY` or `SPAN_AND_EVENT` turn it on |
| `redact` | on | mask secrets in content and exception messages |
| `max_content_chars` | 4,000 | longer strings are cut, and say so |
| `sample_ratio` | 1.0 | keep this share of traces, whole (head sampling) |
| `prices` | Claude's | add `{model: ModelPrice(input=..., output=...)}` |

If the application already registers a tracer provider, skip `configure()`: agent-trace's spans go
to it like any other library's.

## Development

```sh
pip install -e ".[dev,otlp]" && npm ci
ruff check . && ruff format --check . && mypy && mypy --strict examples/*.py eval/*.py
pytest                        # 153 tests, no network, no key, no collector
                              # (2 need llm-router and grounded installed, else skip)
npx vitest run                # the viewer's model and page, against the Python reader's answers
python eval/overhead.py       # the overhead table
python eval/redaction.py      # the redaction table
```

The tests use OpenTelemetry's in-memory exporter. They cover every span the decorators make, from
real Claude `Message` objects and the real SDK over a mock transport; nesting across threads, tasks
and generators; errors, retries and sampling; every cost rule against examples worked by hand; every
redaction pattern firing and staying quiet; OTLP/JSON round trips; OTLP/HTTP against a local server
that decodes the protobuf; the reader's totals with the SDK's span nested inside; the CLI and the
page (a span named `</script>` stays text); the examples; the live run's script, offline; and both
measurements (the redaction numbers reproduce exactly). The viewer's JavaScript model is held to the
Python reader's answers on the same trace files, and the page is tested in jsdom.

CI runs lint and types, the tests on Python 3.12, 3.13 and 3.14, the viewer on Node 20 and 22, and
the examples against llm-router and grounded at pinned commits.

| Path | What it holds |
|---|---|
| `src/agent_trace` | attributes, config, redaction, extraction, cost, the decorators, OTLP/JSON, export, the reader, the CLI |
| `src/agent_trace/viewer` | the static viewer: `index.html`, `style.css`, `model.js`, `app.js` |
| `examples/` | the support agent and its recorded responses, the llm-router and grounded examples, their traces |
| `eval/` | the overhead benchmark, the redaction corpus and check, the live run, their results |
| `docs/IMPLEMENTATION_PLAN.md` | the plan, written before the code, with primers on spans, OTLP, the conventions, sampling and redaction |

Built on 3 December 2026.

## What it doesn't promise

- **The attribute names can change.** Every GenAI attribute is still Development status.
- **Redaction finds shapes, not meaning.** Names, addresses, and secrets said in words get through,
  as the measurement shows. Keep content off unless you need it, and treat a trace with content as
  being as sensitive as the conversation itself.
- **The redaction numbers are on my own corpus**: 62 values written by the same person as the
  patterns, if before them. Real data will have shapes it doesn't.
- **Prices go stale.** The table is dated 3 December 2026; check `agent-trace prices` against the
  pricing page. Batch, fast mode, US-only inference and web search fees aren't priced.
- **No automatic instrumentation.** It traces what you decorate; it never patches a library.
- **No tail sampling.** "Keep every trace with an error" needs a collector's tail sampling.
- **The overhead numbers are one old laptop.** Rerun `eval/overhead.py` on yours.
- **One real run.** Three questions and six calls to one model. The token check is against the
  SDK's own spans, not against the invoice.

## Licence

MIT
