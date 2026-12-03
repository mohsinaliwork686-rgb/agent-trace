"""The decorators and context managers that turn agent code into spans.

- ``traced_run``: an agent run (``invoke_agent``) or a workflow (``invoke_workflow``), the root that
  everything inside nests under. At the end it carries the run's tokens, cost and call counts.
- ``@traced_llm``: one model call (``chat {model}``, kind CLIENT), with the request read from the
  call's arguments and the usage from what it returns (see extract.py).
- ``@traced_tool``: one tool call (``execute_tool {name}``).
- ``@traced_retrieval``: one search over documents (``retrieval``).
- ``traced_step``: any other step, a plain span.
- ``tool_call_id``: hands the id the model gave a tool call to the next ``@traced_tool`` span.

The decorators work on plain, ``async``, generator and async generator functions. A generator's span
lasts from its first item until it is exhausted or closed, and it is current only while the
generator runs, never while its caller handles an item.

Tracing never changes what the function does: it returns the same value, raises the same exception,
and if reading a request or response fails, the span just has less on it.
"""

from __future__ import annotations

import functools
import inspect
import logging
import threading
import traceback
from collections import OrderedDict
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Generator,
    Iterable,
    Iterator,
    Mapping,
)
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from decimal import Decimal
from types import TracebackType
from typing import Any, Literal, ParamSpec, TypeVar, cast, overload

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import Span, SpanKind, Status, StatusCode, Tracer, TracerProvider

from agent_trace import __version__, config
from agent_trace import attributes as attr
from agent_trace.cost import Usage, cost_of
from agent_trace.extract import (
    LLMRequest,
    LLMResponse,
    get,
    input_messages,
    plain,
    read_request,
    read_response,
    system_instructions,
)
from agent_trace.redact import Redactor

log = logging.getLogger("agent_trace")

P = ParamSpec("P")
R = TypeVar("R")

SCOPE = "agent_trace"
RunKind = Literal["agent", "workflow"]

# ----------------------------------------------------------------------------- the tracer

_override: TracerProvider | None = None
_global_tracer: Tracer | None = None
_override_tracer: Tracer | None = None


def tracer() -> Tracer:
    """agent-trace's tracer: from ``use_tracer_provider`` if set, else the global provider.

    The global one is fetched once. Before an application registers a provider it is a proxy that
    starts delegating as soon as one is registered, so caching it is safe.
    """
    global _global_tracer
    if _override_tracer is not None:
        return _override_tracer
    if _global_tracer is None:
        _global_tracer = trace.get_tracer(SCOPE, __version__)
    return _global_tracer


def set_tracer_provider(provider: TracerProvider | None) -> None:
    """Send agent-trace's spans to ``provider`` without touching the global provider."""
    global _override, _override_tracer
    _override = provider
    _override_tracer = provider.get_tracer(SCOPE, __version__) if provider is not None else None


@contextmanager
def use_tracer_provider(provider: TracerProvider) -> Iterator[TracerProvider]:
    before = _override
    set_tracer_provider(provider)
    try:
        yield provider
    finally:
        set_tracer_provider(before)


# ----------------------------------------------------------------------------- run state


@dataclass
class _RunTotals:
    usage: Usage = field(default_factory=Usage)
    cost: Decimal = Decimal(0)
    #: Model calls with usage and a price, and with usage but no price.
    priced: int = 0
    unpriced: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add_llm(self, usage: Usage | None, cost: Decimal | None) -> None:
        with self.lock:
            self.llm_calls += 1
            if usage is not None:
                self.usage = self.usage + usage
                if cost is None:
                    self.unpriced += 1
                else:
                    self.priced += 1
                    self.cost += cost

    def add_tool(self) -> None:
        with self.lock:
            self.tool_calls += 1

    def add_run(self, inner: _RunTotals) -> None:
        with self.lock:
            self.usage = self.usage + inner.usage
            self.cost += inner.cost
            self.priced += inner.priced
            self.unpriced += inner.unpriced
            self.llm_calls += inner.llm_calls
            self.tool_calls += inner.tool_calls


_run: ContextVar[_RunTotals | None] = ContextVar("agent_trace_run", default=None)
_conversation: ContextVar[str | None] = ContextVar("agent_trace_conversation", default=None)
_pending_call_id: ContextVar[str | None] = ContextVar("agent_trace_tool_call_id", default=None)


@contextmanager
def tool_call_id(call_id: str | None) -> Iterator[None]:
    """The next ``@traced_tool`` call inside this block records ``call_id`` as
    ``gen_ai.tool.call.id``: the id the model gave the call, such as Claude's ``toolu_…``."""
    token = _pending_call_id.set(call_id)
    try:
        yield
    finally:
        _pending_call_id.reset(token)


# ----------------------------------------------------------------------------- attempts

_attempts: OrderedDict[tuple[int, int, str], int] = OrderedDict()
_attempts_lock = threading.Lock()
_MAX_ATTEMPT_KEYS = 10_000


def _next_attempt(parent: Span, key: str) -> int:
    """1 for the first call with this key under ``parent``, then 2, 3, ...; 1 for root spans."""
    context = parent.get_span_context()
    if not context.is_valid:
        return 1
    slot = (context.trace_id, context.span_id, key)
    with _attempts_lock:
        count = _attempts.pop(slot, 0) + 1
        _attempts[slot] = count
        while len(_attempts) > _MAX_ATTEMPT_KEYS:
            _attempts.popitem(last=False)
    return count


# ----------------------------------------------------------------------------- errors


def error_type(error: BaseException) -> str:
    """The provider's HTTP status when the exception carries one, else its class name.

    ``anthropic.APIStatusError`` has ``status_code``; llm-router's ``ProviderError`` has
    ``status``. Built-in exceptions are named bare (``TimeoutError``), others with their module.
    """
    for name in ("status_code", "status"):
        status = getattr(error, name, None)
        if isinstance(status, int) and not isinstance(status, bool):
            return str(status)
    kind = type(error)
    if kind.__module__ == "builtins":
        return kind.__qualname__
    return f"{kind.__module__}.{kind.__qualname__}"


_INTERRUPTIONS = (GeneratorExit, KeyboardInterrupt)


def _cancelled(error: BaseException) -> bool:
    return isinstance(error, _INTERRUPTIONS) or type(error).__name__ == "CancelledError"


def record_error(span: Span, error: BaseException) -> None:
    """Status ERROR, ``error.type``, and an ``exception`` event whose message and stack trace are
    redacted (unless redaction is off): an exception message is recorded even with content off."""
    settings = config.current()
    message = str(error)
    stack = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    if settings.redact:
        redactor = Redactor(max_chars=settings.max_content_chars)
        message, _ = redactor.text(message)
        stack, _ = redactor.text(stack)
    kind = error_type(error)
    span.set_attribute(attr.ERROR_TYPE, kind)
    span.add_event(
        attr.EXCEPTION_EVENT,
        {
            attr.EXCEPTION_TYPE: f"{type(error).__module__}.{type(error).__qualname__}",
            attr.EXCEPTION_MESSAGE: message,
            attr.EXCEPTION_STACKTRACE: stack,
        },
    )
    span.set_status(Status(StatusCode.ERROR, f"{kind}: {message}"[:500]))


# ----------------------------------------------------------------------------- content


class _Content:
    """Sets content attributes on a span, if capture is on, redacted, counting what was masked."""

    def __init__(self, span: Span) -> None:
        self.span = span
        self.settings = config.current()
        self.masked = 0

    @property
    def on(self) -> bool:
        return self.settings.capture_content

    def set(self, name: str, value: Any) -> None:
        if not self.on or value is None:
            return
        value = plain(value)
        if self.settings.redact:
            value, count = Redactor(max_chars=self.settings.max_content_chars).value(value)
            self.masked += count
        self.span.set_attribute(name, value)

    def close(self) -> None:
        if self.masked:
            self.span.set_attribute(attr.REDACTIONS, self.masked)


# ----------------------------------------------------------------------------- one traced call


class _Call:
    """The life of one span: started, made current, given attributes, ended exactly once."""

    def __init__(self, name: str, kind: SpanKind, attributes: Mapping[str, Any]) -> None:
        self.span = tracer().start_span(name, kind=kind, attributes=dict(attributes))
        self.recording = self.span.is_recording()
        self.content = _Content(self.span)
        self._token: Token[Context] | None = None
        self._ended = False

    def attach(self) -> None:
        self._token = otel_context.attach(trace.set_span_in_context(self.span))

    def detach(self) -> None:
        if self._token is not None:
            otel_context.detach(self._token)
            self._token = None

    def end(self, error: BaseException | None = None) -> None:
        if self._ended:
            return
        self._ended = True
        try:
            if error is not None and not _cancelled(error) and self.recording:
                record_error(self.span, error)
            self.content.close()
        except Exception:  # never let tracing break the call
            log.debug("could not finish a span", exc_info=True)
        self.span.end()


def _safely(action: Callable[[], None]) -> None:
    try:
        action()
    except Exception:
        log.debug("agent-trace could not read a call", exc_info=True)


class _Hooks:
    """What a decorator does at the start and end of a call, and with each streamed item."""

    def start(self, call: _Call, arguments: Mapping[str, Any]) -> None:
        pass

    def item(self, call: _Call, item: Any) -> None:
        pass

    def finish(self, call: _Call, result: Any, error: BaseException | None) -> None:
        pass

    def name(self) -> str:
        raise NotImplementedError

    def kind(self) -> SpanKind:
        return SpanKind.INTERNAL

    def attributes(self) -> dict[str, Any]:
        return {}


def _decorate[**P, R](fn: Callable[P, R], make_hooks: Callable[[], _Hooks]) -> Callable[P, R]:
    """Wrap ``fn`` (plain, async, generator or async generator) so each call is a span."""
    signature = inspect.signature(fn)
    var_keyword = next(
        (p.name for p in signature.parameters.values() if p.kind is p.VAR_KEYWORD), None
    )

    def arguments(args: Any, kwargs: Any) -> dict[str, Any]:
        """The call's arguments by name, defaults filled in, ``**kwargs`` spread out."""
        try:
            bound = signature.bind_partial(*args, **kwargs)
            bound.apply_defaults()
        except TypeError:
            return dict(kwargs)
        named = {k: v for k, v in bound.arguments.items() if k not in ("self", "cls")}
        if var_keyword is not None:
            named.update(named.pop(var_keyword, None) or {})
        return named

    def begin(args: Any, kwargs: Any) -> tuple[_Call, _Hooks] | None:
        try:
            hooks = make_hooks()
            call = _Call(hooks.name(), hooks.kind(), hooks.attributes())
            if call.recording:
                hooks.start(call, arguments(args, kwargs))
            return call, hooks
        except Exception:
            log.debug("agent-trace could not start a span", exc_info=True)
            return None

    def finish(call: _Call, hooks: _Hooks, result: Any, error: BaseException | None) -> None:
        if call.recording:
            _safely(lambda: hooks.finish(call, result, error))
        call.end(error)

    if inspect.isasyncgenfunction(fn):
        async_gen_fn = cast(Callable[..., AsyncGenerator[Any, Any]], fn)

        @functools.wraps(fn)
        async def async_gen_wrapper(*args: Any, **kwargs: Any) -> AsyncGenerator[Any, Any]:
            started = begin(args, kwargs)
            if started is None:
                async for item in async_gen_fn(*args, **kwargs):
                    yield item
                return
            call, hooks = started
            inner = async_gen_fn(*args, **kwargs)
            sent: Any = None
            while True:
                call.attach()
                try:
                    item = await inner.asend(sent)
                except StopAsyncIteration:
                    call.detach()
                    finish(call, hooks, None, None)
                    return
                except BaseException as error:
                    call.detach()
                    finish(call, hooks, None, error)
                    raise
                call.detach()
                if call.recording:
                    _safely(functools.partial(hooks.item, call, item))
                try:
                    sent = yield item
                except BaseException as error:
                    await inner.aclose()
                    finish(call, hooks, None, error)
                    raise

        return cast(Callable[P, R], async_gen_wrapper)

    if inspect.isgeneratorfunction(fn):
        gen_fn = cast(Callable[..., Generator[Any, Any, Any]], fn)

        @functools.wraps(fn)
        def gen_wrapper(*args: Any, **kwargs: Any) -> Generator[Any, Any, Any]:
            started = begin(args, kwargs)
            if started is None:
                return (yield from gen_fn(*args, **kwargs))
            call, hooks = started
            inner = gen_fn(*args, **kwargs)
            sent: Any = None
            while True:
                call.attach()
                try:
                    item = inner.send(sent)
                except StopIteration as stop:
                    call.detach()
                    finish(call, hooks, None, None)
                    return stop.value
                except BaseException as error:
                    call.detach()
                    finish(call, hooks, None, error)
                    raise
                call.detach()
                if call.recording:
                    _safely(functools.partial(hooks.item, call, item))
                try:
                    sent = yield item
                except BaseException as error:
                    inner.close()
                    finish(call, hooks, None, error)
                    raise

        return cast(Callable[P, R], gen_wrapper)

    if inspect.iscoroutinefunction(fn):
        async_fn = cast(Callable[..., Awaitable[Any]], fn)

        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            started = begin(args, kwargs)
            if started is None:
                return await async_fn(*args, **kwargs)
            call, hooks = started
            call.attach()
            try:
                result = await async_fn(*args, **kwargs)
            except BaseException as error:
                call.detach()
                finish(call, hooks, None, error)
                raise
            call.detach()
            finish(call, hooks, result, None)
            return result

        return cast(Callable[P, R], async_wrapper)

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        started = begin(args, kwargs)
        if started is None:
            return fn(*args, **kwargs)
        call, hooks = started
        call.attach()
        try:
            result = fn(*args, **kwargs)
        except BaseException as error:
            call.detach()
            finish(call, hooks, None, error)
            raise
        call.detach()
        finish(call, hooks, result, None)
        return result

    return wrapper


# ----------------------------------------------------------------------------- model calls


class _LLMHooks(_Hooks):
    def __init__(
        self,
        key: str,
        provider: str | None,
        model: str | None,
        operation: str,
        read_req: Callable[[Mapping[str, Any]], LLMRequest],
        read_resp: Callable[[Any], LLMResponse | None],
        streaming: bool,
    ) -> None:
        self.key = key
        self.provider = provider
        self.model = model
        self.operation = operation
        self.read_req = read_req
        self.read_resp = read_resp
        self.streaming = streaming
        self.run = _run.get()
        self.response: LLMResponse | None = None
        self.streamed_text: list[str] = []

    def name(self) -> str:
        return self.operation

    def kind(self) -> SpanKind:
        return SpanKind.CLIENT

    def attributes(self) -> dict[str, Any]:
        values: dict[str, Any] = {attr.GEN_AI_OPERATION_NAME: self.operation}
        if self.provider:
            values[attr.GEN_AI_PROVIDER_NAME] = self.provider
        conversation = _conversation.get()
        if conversation:
            values[attr.GEN_AI_CONVERSATION_ID] = conversation
        return values

    def start(self, call: _Call, arguments: Mapping[str, Any]) -> None:
        span = call.span
        request = self.read_req(arguments)
        model = self.model or request.model
        if model:
            self.model = model
            span.update_name(f"{self.operation} {model}")
            span.set_attribute(attr.GEN_AI_REQUEST_MODEL, model)
        optional: dict[str, Any] = {
            attr.GEN_AI_REQUEST_MAX_TOKENS: request.max_tokens,
            attr.GEN_AI_REQUEST_TEMPERATURE: request.temperature,
            attr.GEN_AI_REQUEST_TOP_P: request.top_p,
            attr.GEN_AI_REQUEST_TOP_K: request.top_k,
            attr.GEN_AI_REQUEST_STOP_SEQUENCES: request.stop_sequences,
            attr.GEN_AI_REQUEST_REASONING_LEVEL: request.reasoning_level,
            attr.GEN_AI_REQUEST_STREAM: True if self.streaming else request.stream,
        }
        for name, value in optional.items():
            if value is not None:
                span.set_attribute(name, value)
        parent = trace.get_current_span(otel_context.get_current())
        span.set_attribute(attr.ATTEMPT, _next_attempt(parent, f"llm:{self.key}:{model}"))
        if call.content.on:
            call.content.set(attr.GEN_AI_SYSTEM_INSTRUCTIONS, system_instructions(request.system))
            call.content.set(attr.GEN_AI_INPUT_MESSAGES, input_messages(request.messages))

    def item(self, call: _Call, item: Any) -> None:
        response = self.read_resp(item)
        if response is not None:
            self.response = response if self.response is None else self.response.merged(response)
        elif call.content.on:
            text = item if isinstance(item, str) else get(item, "text")
            if isinstance(text, str):
                self.streamed_text.append(text)

    def finish(self, call: _Call, result: Any, error: BaseException | None) -> None:
        usage: Usage | None = None
        dollars: Decimal | None = None
        try:
            if error is None and result is not None:
                response = self.read_resp(result)
                if response is not None:
                    self.response = response
            if error is not None and _cancelled(error):
                # A stream its caller closed early: the conventions' finish reason for that.
                known = self.response or LLMResponse()
                if not known.finish_reasons:
                    self.response = known.model_copy(update={"finish_reasons": ("interrupted",)})
            if self.response is not None:
                usage, dollars = self._record(call, self.response)
            if self.streamed_text and call.content.on:
                parts = [{"type": "text", "content": "".join(self.streamed_text)}]
                output = [{"role": "assistant", "parts": parts}]
                call.content.set(attr.GEN_AI_OUTPUT_MESSAGES, output)
        finally:
            if self.run is not None:
                self.run.add_llm(usage, dollars)

    def _record(self, call: _Call, response: LLMResponse) -> tuple[Usage | None, Decimal | None]:
        span = call.span
        if response.provider and not self.provider:
            span.set_attribute(attr.GEN_AI_PROVIDER_NAME, response.provider)
        if response.model:
            span.set_attribute(attr.GEN_AI_RESPONSE_MODEL, response.model)
            if not self.model:
                span.update_name(f"{self.operation} {response.model}")
        if response.id:
            span.set_attribute(attr.GEN_AI_RESPONSE_ID, response.id)
        if response.finish_reasons:
            span.set_attribute(attr.GEN_AI_RESPONSE_FINISH_REASONS, response.finish_reasons)
        call.content.set(attr.GEN_AI_OUTPUT_MESSAGES, response.output)
        usage = response.usage
        if usage is None:
            return None, None
        set_usage(span, usage)
        priced = cost_of(response.model or self.model, usage)
        if priced is None:
            return usage, None
        span.set_attribute(attr.COST_USD, float(priced.usd))
        if priced.assumptions:
            span.set_attribute(attr.COST_ASSUMED, list(priced.assumptions))
        return usage, priced.usd


def set_usage(span: Span, usage: Usage) -> None:
    span.set_attribute(attr.GEN_AI_USAGE_INPUT_TOKENS, usage.input_tokens)
    span.set_attribute(attr.GEN_AI_USAGE_OUTPUT_TOKENS, usage.output_tokens)
    optional = {
        attr.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: usage.cache_read_tokens,
        attr.GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS: usage.cache_write_tokens,
        attr.ANTHROPIC_CACHE_WRITE_5M_TOKENS: usage.cache_write_5m_tokens,
        attr.ANTHROPIC_CACHE_WRITE_1H_TOKENS: usage.cache_write_1h_tokens,
        attr.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: usage.reasoning_output_tokens,
    }
    for name, value in optional.items():
        if value:  # "when available and non-zero", as the conventions say
            span.set_attribute(name, value)


@overload
def traced_llm[**P, R](fn: Callable[P, R], /) -> Callable[P, R]: ...


@overload
def traced_llm(
    fn: None = None,
    /,
    *,
    provider: str | None = None,
    model: str | None = None,
    operation: str = attr.OP_CHAT,
    request: Callable[[Mapping[str, Any]], LLMRequest] | None = None,
    response: Callable[[Any], LLMResponse | None] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def traced_llm[**P, R](
    fn: Callable[P, R] | None = None,
    /,
    *,
    provider: str | None = None,
    model: str | None = None,
    operation: str = attr.OP_CHAT,
    request: Callable[[Mapping[str, Any]], LLMRequest] | None = None,
    response: Callable[[Any], LLMResponse | None] | None = None,
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Trace each call of the function as one model call.

    ``provider`` is the conventions' ``gen_ai.provider.name`` (``anthropic``, ``openai``, ...).
    ``model`` overrides the model read from the call's ``model`` argument. ``request`` and
    ``response`` replace the readers in extract.py for calls of another shape.
    """

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        key = function.__qualname__
        streaming = inspect.isgeneratorfunction(function) or inspect.isasyncgenfunction(function)
        read_req = request or read_request
        read_resp = response or read_response
        return _decorate(
            function,
            lambda: _LLMHooks(key, provider, model, operation, read_req, read_resp, streaming),
        )

    return decorate(fn) if fn is not None else decorate


# ----------------------------------------------------------------------------- tool calls


class _ToolHooks(_Hooks):
    def __init__(self, tool: str, description: str | None, tool_type: str) -> None:
        self.tool = tool
        self.description = description
        self.tool_type = tool_type
        self.run = _run.get()
        self.call_id = _pending_call_id.get()

    def name(self) -> str:
        return f"{attr.OP_EXECUTE_TOOL} {self.tool}"

    def attributes(self) -> dict[str, Any]:
        values: dict[str, Any] = {
            attr.GEN_AI_OPERATION_NAME: attr.OP_EXECUTE_TOOL,
            attr.GEN_AI_TOOL_NAME: self.tool,
            attr.GEN_AI_TOOL_TYPE: self.tool_type,
        }
        if self.description:
            values[attr.GEN_AI_TOOL_DESCRIPTION] = self.description
        if self.call_id:
            values[attr.GEN_AI_TOOL_CALL_ID] = self.call_id
        conversation = _conversation.get()
        if conversation:
            values[attr.GEN_AI_CONVERSATION_ID] = conversation
        return values

    def start(self, call: _Call, arguments: Mapping[str, Any]) -> None:
        parent = trace.get_current_span(otel_context.get_current())
        call.span.set_attribute(attr.ATTEMPT, _next_attempt(parent, f"tool:{self.tool}"))
        call.content.set(attr.GEN_AI_TOOL_CALL_ARGUMENTS, dict(arguments))

    def finish(self, call: _Call, result: Any, error: BaseException | None) -> None:
        if self.run is not None:
            self.run.add_tool()
        if error is None:
            call.content.set(attr.GEN_AI_TOOL_CALL_RESULT, result)


@overload
def traced_tool[**P, R](fn: Callable[P, R], /) -> Callable[P, R]: ...


@overload
def traced_tool(
    fn: None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    tool_type: str = "function",
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def traced_tool[**P, R](
    fn: Callable[P, R] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    tool_type: str = "function",
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Trace each call of the function as one tool call, named after the function by default.

    Arguments and the result are recorded only when content capture is on, and redacted.
    """

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        tool = name or function.__name__

        def hooks() -> _Hooks:
            made = _ToolHooks(tool, description, tool_type)
            # The id belongs to this call only, not to tools it calls in turn.
            _pending_call_id.set(None)
            return made

        return _decorate(function, hooks)

    return decorate(fn) if fn is not None else decorate


# ----------------------------------------------------------------------------- retrieval


_QUERY_ARGS = ("query", "question", "text", "q")
_TOP_K_ARGS = ("k", "top_k", "limit", "n")


class _RetrievalHooks(_Hooks):
    def name(self) -> str:
        return attr.OP_RETRIEVAL

    def attributes(self) -> dict[str, Any]:
        return {attr.GEN_AI_OPERATION_NAME: attr.OP_RETRIEVAL}

    def start(self, call: _Call, arguments: Mapping[str, Any]) -> None:
        for name in _TOP_K_ARGS:
            value = arguments.get(name)
            if isinstance(value, int) and not isinstance(value, bool):
                call.span.set_attribute(attr.GEN_AI_RETRIEVAL_TOP_K, value)
                break
        for name in _QUERY_ARGS:
            value = arguments.get(name)
            if isinstance(value, str):
                call.content.set(attr.GEN_AI_RETRIEVAL_QUERY_TEXT, value)
                break

    def finish(self, call: _Call, result: Any, error: BaseException | None) -> None:
        if error is not None or result is None:
            return
        hits = get(result, "hits")
        items = hits if hits is not None else result
        if not isinstance(items, Iterable) or isinstance(items, str | bytes | Mapping):
            return
        listed = list(items)
        call.span.set_attribute(attr.RETRIEVAL_RETURNED, len(listed))
        if call.content.on:
            call.content.set(attr.GEN_AI_RETRIEVAL_DOCUMENTS, [_document(i) for i in listed])


def _document(item: Any) -> dict[str, Any]:
    """``{"id": ..., "score": ...}`` from a hit, or from a hit's ``passage``."""
    inner = get(item, "passage")
    source = inner if inner is not None else item
    found = {"id": get(source, "id"), "score": get(item, "score")}
    return {k: plain(v) for k, v in found.items() if v is not None}


@overload
def traced_retrieval[**P, R](fn: Callable[P, R], /) -> Callable[P, R]: ...


@overload
def traced_retrieval(fn: None = None, /) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def traced_retrieval[**P, R](
    fn: Callable[P, R] | None = None, /
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Trace each call as a search over documents: ``top_k`` from an argument named ``k``,
    ``top_k`` or ``limit``; how many came back; the query and the hits only with content on."""

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        return _decorate(function, _RetrievalHooks)

    return decorate(fn) if fn is not None else decorate


# ----------------------------------------------------------------------------- steps and runs


class _Block:
    """A span as a ``with`` block and as a decorator for plain and ``async`` functions."""

    def __init__(self) -> None:
        self._call: _Call | None = None

    def _open(self) -> _Call:
        raise NotImplementedError

    def _closing(self, call: _Call, error: BaseException | None) -> None:
        pass

    def __enter__(self) -> Span:
        self._call = self._open()
        self._call.attach()
        return self._call.span

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        call, self._call = self._call, None
        if call is None:
            return
        call.detach()
        if call.recording:
            _safely(lambda: self._closing(call, error))
        call.end(error)

    def __call__(self, fn: Callable[P, R]) -> Callable[P, R]:
        if inspect.isgeneratorfunction(fn) or inspect.isasyncgenfunction(fn):
            # A with-block around the call would end the span before the first item. Asking for
            # the hooks now raises at decoration time for blocks that can't wrap a generator.
            self._generator_hooks()
            return _decorate(cast(Callable[P, R], fn), self._generator_hooks)
        if inspect.iscoroutinefunction(fn):
            async_fn = cast(Callable[..., Awaitable[Any]], fn)

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with self._fresh():
                    return await async_fn(*args, **kwargs)

            return cast(Callable[P, R], async_wrapper)

        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with self._fresh():
                return fn(*args, **kwargs)

        return wrapper

    def _fresh(self) -> _Block:
        """A new block with the same settings, so one decorated function can run concurrently."""
        raise NotImplementedError

    def _generator_hooks(self) -> _Hooks:
        raise TypeError(
            f"{type(self).__name__} can't decorate a generator; use it as a with-block inside it"
        )


class _StepHooks(_Hooks):
    def __init__(self, name: str, attributes: Mapping[str, Any]) -> None:
        self._name = name
        self._attributes = dict(attributes)

    def name(self) -> str:
        return self._name

    def attributes(self) -> dict[str, Any]:
        return self._attributes


class traced_step(_Block):  # noqa: N801 - used like a function, as contextlib's are
    """Any other step of a run, as a plain span: ``with traced_step("verify"): ...``."""

    def __init__(self, name: str, **attributes: Any) -> None:
        super().__init__()
        self.name = name
        self.attributes = attributes

    def _open(self) -> _Call:
        return _Call(self.name, SpanKind.INTERNAL, self.attributes)

    def _fresh(self) -> _Block:
        return traced_step(self.name, **self.attributes)

    def _generator_hooks(self) -> _Hooks:
        return _StepHooks(self.name, self.attributes)


class traced_run(_Block):  # noqa: N801
    """One agent run (``kind="agent"``) or workflow (``kind="workflow"``), the root of its trace.

    Every traced call inside nests under it, in threads and tasks started inside it too, as long as
    they copy the context (asyncio tasks do). At the end it carries the tokens and cost of the
    model calls inside it, nested runs included, and how many model and tool calls there were.
    ``conversation_id`` is the conversation's own id, if it has one; it is passed on to every span
    inside. The conventions forbid making one up.
    """

    def __init__(
        self,
        name: str,
        *,
        kind: RunKind = "agent",
        description: str | None = None,
        conversation_id: str | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.kind = kind
        self.description = description
        self.conversation_id = conversation_id
        self._totals: _RunTotals | None = None
        self._outer: _RunTotals | None = None
        self._tokens: list[Any] = []

    @property
    def operation(self) -> str:
        return attr.OP_INVOKE_AGENT if self.kind == "agent" else attr.OP_INVOKE_WORKFLOW

    def _open(self) -> _Call:
        conversation = self.conversation_id or _conversation.get()
        values: dict[str, Any] = {
            attr.GEN_AI_OPERATION_NAME: self.operation,
            attr.GEN_AI_AGENT_NAME: self.name,
        }
        if self.description:
            values[attr.GEN_AI_AGENT_DESCRIPTION] = self.description
        if conversation:
            values[attr.GEN_AI_CONVERSATION_ID] = conversation
        call = _Call(f"{self.operation} {self.name}", SpanKind.INTERNAL, values)
        self._outer = _run.get()
        self._totals = _RunTotals()
        self._tokens = [_run.set(self._totals), _conversation.set(conversation)]
        return call

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        run_token, conversation_token = self._tokens
        _run.reset(run_token)
        _conversation.reset(conversation_token)
        super().__exit__(kind, error, tb)
        if self._outer is not None and self._totals is not None:
            self._outer.add_run(self._totals)

    def _closing(self, call: _Call, error: BaseException | None) -> None:
        totals = self._totals
        if totals is None:
            return
        span = call.span
        span.set_attribute(attr.LLM_CALLS, totals.llm_calls)
        span.set_attribute(attr.TOOL_CALLS, totals.tool_calls)
        if self.kind == "agent" and totals.llm_calls:
            # The conventions recommend usage totals on agent spans only, not on workflows.
            span.set_attribute(attr.GEN_AI_USAGE_INPUT_TOKENS, totals.usage.input_tokens)
            span.set_attribute(attr.GEN_AI_USAGE_OUTPUT_TOKENS, totals.usage.output_tokens)
        if totals.priced:
            span.set_attribute(attr.COST_USD, float(totals.cost))
        if totals.unpriced:
            note = f"{totals.unpriced} model call(s) had no price and are not in the cost"
            span.set_attribute(attr.COST_ASSUMED, [note])

    def _fresh(self) -> _Block:
        return traced_run(
            self.name,
            kind=self.kind,
            description=self.description,
            conversation_id=self.conversation_id,
        )
