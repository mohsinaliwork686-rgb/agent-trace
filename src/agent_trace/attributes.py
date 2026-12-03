"""Every attribute and operation name agent-trace writes, in one place.

The ``gen_ai.*`` names follow the OpenTelemetry GenAI semantic conventions **v0.1.0** (released 21
November 2026, github.com/open-telemetry/semantic-conventions-genai). Every one of them has status
*Development*: they can still change, and when they do this is the only file to edit.
``tests/data/genai-semconv-v0.1.0.txt`` is a snapshot of that release's registry, and a test checks
every ``gen_ai.*`` name here against it.

The ``error.*``, ``exception.*`` and ``server.*`` names come from the core semantic conventions and
are *Stable*. The ``agent_trace.*`` names are this library's own: the conventions have no cost or
attempt attributes.

Why not import the constants from ``opentelemetry-semantic-conventions``? Its latest release
(0.66b3) predates v0.1.0: it still spells cache writes ``gen_ai.usage.cache_creation.input_tokens``
and has no ``gen_ai.request.reasoning.level``.
"""

from __future__ import annotations

from typing import Final

# ----------------------------------------------------------------------------- operation names
# Values of gen_ai.operation.name (well-known values in v0.1.0).

OP_CHAT: Final = "chat"
OP_TEXT_COMPLETION: Final = "text_completion"
OP_GENERATE_CONTENT: Final = "generate_content"
OP_EXECUTE_TOOL: Final = "execute_tool"
OP_INVOKE_AGENT: Final = "invoke_agent"
OP_INVOKE_WORKFLOW: Final = "invoke_workflow"
OP_RETRIEVAL: Final = "retrieval"
OP_EMBEDDINGS: Final = "embeddings"

#: Operations whose spans are inference spans: one model call each. Token totals are summed over
#: these only (and only the outermost of them), as the conventions advise.
INFERENCE_OPERATIONS: Final = frozenset({OP_CHAT, OP_TEXT_COMPLETION, OP_GENERATE_CONTENT})

# ----------------------------------------------------------------------------- on every GenAI span

GEN_AI_OPERATION_NAME: Final = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME: Final = "gen_ai.provider.name"
GEN_AI_CONVERSATION_ID: Final = "gen_ai.conversation.id"

# ----------------------------------------------------------------------------- agent runs

GEN_AI_AGENT_NAME: Final = "gen_ai.agent.name"
GEN_AI_AGENT_DESCRIPTION: Final = "gen_ai.agent.description"

# ------------------------------------------------------------------------- model calls: request

GEN_AI_REQUEST_MODEL: Final = "gen_ai.request.model"
GEN_AI_REQUEST_MAX_TOKENS: Final = "gen_ai.request.max_tokens"
GEN_AI_REQUEST_TEMPERATURE: Final = "gen_ai.request.temperature"
GEN_AI_REQUEST_TOP_P: Final = "gen_ai.request.top_p"
GEN_AI_REQUEST_TOP_K: Final = "gen_ai.request.top_k"
GEN_AI_REQUEST_STOP_SEQUENCES: Final = "gen_ai.request.stop_sequences"
#: The requested thinking effort. For Claude, ``output_config.effort`` (the Anthropic page of the
#: conventions says so).
GEN_AI_REQUEST_REASONING_LEVEL: Final = "gen_ai.request.reasoning.level"
GEN_AI_REQUEST_STREAM: Final = "gen_ai.request.stream"

# ------------------------------------------------------------------------ model calls: response

GEN_AI_RESPONSE_MODEL: Final = "gen_ai.response.model"
GEN_AI_RESPONSE_ID: Final = "gen_ai.response.id"
GEN_AI_RESPONSE_FINISH_REASONS: Final = "gen_ai.response.finish_reasons"

# ----------------------------------------------------------------------------- token usage
# gen_ai.usage.input_tokens INCLUDES cache reads and writes; the cache counts are parts of it.
# Anthropic's own usage.input_tokens excludes them, so for Claude it is the sum of all three.

GEN_AI_USAGE_INPUT_TOKENS: Final = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS: Final = "gen_ai.usage.output_tokens"
GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: Final = "gen_ai.usage.cache_read.input_tokens"
GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS: Final = "gen_ai.usage.cache_write.input_tokens"
GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: Final = "gen_ai.usage.reasoning.output_tokens"

#: How many cache-write tokens went to the 5-minute and the 1-hour cache, which are priced
#: differently. Not GenAI names: the same ones the Anthropic SDK writes on its own spans.
ANTHROPIC_CACHE_WRITE_5M_TOKENS: Final = "anthropic.usage.cache_creation.ephemeral_5m_input_tokens"
ANTHROPIC_CACHE_WRITE_1H_TOKENS: Final = "anthropic.usage.cache_creation.ephemeral_1h_input_tokens"

# ----------------------------------------------------------------------------- content (opt-in)
# Recorded only when content capture is on, and redacted first. Structured values, not JSON
# strings, as v0.1.0 requires.

GEN_AI_SYSTEM_INSTRUCTIONS: Final = "gen_ai.system_instructions"
GEN_AI_INPUT_MESSAGES: Final = "gen_ai.input.messages"
GEN_AI_OUTPUT_MESSAGES: Final = "gen_ai.output.messages"

# ----------------------------------------------------------------------------- tool calls

GEN_AI_TOOL_NAME: Final = "gen_ai.tool.name"
GEN_AI_TOOL_TYPE: Final = "gen_ai.tool.type"
GEN_AI_TOOL_DESCRIPTION: Final = "gen_ai.tool.description"
GEN_AI_TOOL_CALL_ID: Final = "gen_ai.tool.call.id"
GEN_AI_TOOL_CALL_ARGUMENTS: Final = "gen_ai.tool.call.arguments"  # opt-in
GEN_AI_TOOL_CALL_RESULT: Final = "gen_ai.tool.call.result"  # opt-in

# ----------------------------------------------------------------------------- retrieval

GEN_AI_RETRIEVAL_TOP_K: Final = "gen_ai.retrieval.top_k"
GEN_AI_RETRIEVAL_QUERY_TEXT: Final = "gen_ai.retrieval.query.text"  # opt-in
GEN_AI_RETRIEVAL_DOCUMENTS: Final = "gen_ai.retrieval.documents"  # opt-in

# ----------------------------------------------------------------------------- errors (Stable)

ERROR_TYPE: Final = "error.type"
EXCEPTION_TYPE: Final = "exception.type"
EXCEPTION_MESSAGE: Final = "exception.message"
EXCEPTION_STACKTRACE: Final = "exception.stacktrace"
EXCEPTION_EVENT: Final = "exception"

# ------------------------------------------------------------------------- agent-trace's own

#: What the call cost in US dollars, from its token usage and the price table (cost.py). Absent
#: when the model has no known price: never a guess.
COST_USD: Final = "agent_trace.cost.usd"
#: Set when the cost rests on an assumption, such as cache writes of unknown duration priced as
#: 5-minute writes.
COST_ASSUMED: Final = "agent_trace.cost.assumed"
#: 1 for the first call to this model (or tool) under the same parent span, 2 for the next, and so
#: on. A retry is an attempt above 1 whose previous attempt failed.
ATTEMPT: Final = "agent_trace.attempt"
#: On a run: how many model and tool calls happened inside it.
LLM_CALLS: Final = "agent_trace.llm.calls"
TOOL_CALLS: Final = "agent_trace.tool.calls"
#: On a retrieval: how many documents came back.
RETRIEVAL_RETURNED: Final = "agent_trace.retrieval.returned"
#: How many strings redaction changed on this span, so a reader knows content was masked.
REDACTIONS: Final = "agent_trace.redactions"

#: Every name above that belongs to the GenAI conventions, for the registry test.
GEN_AI_NAMES: Final = frozenset(
    value
    for name, value in dict(globals()).items()
    if name.startswith("GEN_AI_") and isinstance(value, str) and value.startswith("gen_ai.")
)
