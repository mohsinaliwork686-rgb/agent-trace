"""The decorators: the spans they make, how they nest, and what they never change."""

from __future__ import annotations

import asyncio
import contextvars
import threading
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from typing import Any

import pytest
import redaction_corpus as corpus
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF
from opentelemetry.trace import SpanKind, StatusCode

from agent_trace import config
from agent_trace.extract import LLMResponse
from agent_trace.instrument import (
    error_type,
    tool_call_id,
    traced_llm,
    traced_retrieval,
    traced_run,
    traced_step,
    traced_tool,
)
from agent_trace.testing import capture_spans
from helpers import message, message_json, sdk_client

CONTENT_ON = config.Settings(capture_content=True)


def attrs(span: Any) -> dict[str, Any]:
    return dict(span.attributes or {})


# ----------------------------------------------------------------------------- model calls


@traced_llm(provider="anthropic")
def ask(messages: list[dict[str, Any]], model: str = "claude-opus-5-5", **extra: Any) -> Any:
    return message(model=model, cache_read=1000, input_tokens=200, output_tokens=50)


def test_a_model_call_is_a_client_span_with_the_conventions_attributes() -> None:
    with capture_spans() as spans:
        ask([{"role": "user", "content": "hi"}], max_tokens=512, output_config={"effort": "low"})
    span = spans.one("chat claude-opus-5-5")
    assert span.kind is SpanKind.CLIENT
    a = attrs(span)
    assert a["gen_ai.operation.name"] == "chat"
    assert a["gen_ai.provider.name"] == "anthropic"
    assert a["gen_ai.request.model"] == "claude-opus-5-5"
    assert a["gen_ai.request.max_tokens"] == 512
    assert a["gen_ai.request.reasoning.level"] == "low"
    assert a["gen_ai.response.model"] == "claude-opus-5-5"
    assert a["gen_ai.response.id"] == "msg_test_01"
    assert a["gen_ai.response.finish_reasons"] == ("end_turn",)
    # Claude's input_tokens excludes the cache; the conventions' total includes it.
    assert a["gen_ai.usage.input_tokens"] == 1200
    assert a["gen_ai.usage.cache_read.input_tokens"] == 1000
    assert a["gen_ai.usage.output_tokens"] == 50
    assert "gen_ai.usage.cache_write.input_tokens" not in a  # zero: not reported
    # 200 x $4 + 1,000 x $0.20 + 50 x $20, per million.
    assert a["agent_trace.cost.usd"] == pytest.approx(0.002)
    assert a["agent_trace.attempt"] == 1
    assert span.status.status_code is StatusCode.UNSET


def test_the_real_sdk_through_a_decorated_function_gives_one_span_when_its_own_is_off() -> None:
    seen: list[dict[str, Any]] = []
    client = sdk_client(lambda body: (200, message_json()), seen, open_telemetry=False)

    @traced_llm(provider="anthropic")
    def call(model: str, max_tokens: int, messages: list[dict[str, Any]]) -> Any:
        return client.messages.create(model=model, max_tokens=max_tokens, messages=messages)

    with capture_spans() as spans:
        result = call("claude-opus-5-5", 1024, [{"role": "user", "content": "hi"}])
    assert result.content[0].text == "Hello."
    assert seen[0]["model"] == "claude-opus-5-5"
    assert [s.name for s in spans.spans] == ["chat claude-opus-5-5"]
    assert attrs(spans.spans[0])["gen_ai.usage.input_tokens"] == 1200


def test_an_openai_style_completion_is_read() -> None:
    @traced_llm(provider="openai")
    def call(model: str) -> dict[str, Any]:
        return {
            "id": "chatcmpl-1",
            "model": "gpt-test",
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 5},
        }

    with capture_spans() as spans:
        call("gpt-test")
    a = attrs(spans.one("chat gpt-test"))
    assert a["gen_ai.usage.input_tokens"] == 30
    assert a["gen_ai.response.finish_reasons"] == ("stop",)
    assert "agent_trace.cost.usd" not in a  # no price for it: no guess


@dataclass(frozen=True)
class RouterUsage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class RouterCompletion:
    """The shape of llm-router's ``Completion``."""

    text: str
    finish_reason: str
    usage: RouterUsage
    model: str


def test_a_completion_with_its_own_usage_shape_is_read() -> None:
    @traced_llm(provider="simulated", model="sim-budget")
    def call() -> RouterCompletion:
        return RouterCompletion("hi", "stop", RouterUsage(10, 3), "sim-budget-v1")

    with capture_spans() as spans:
        call()
    a = attrs(spans.one("chat sim-budget"))
    assert a["gen_ai.response.model"] == "sim-budget-v1"
    assert a["gen_ai.usage.input_tokens"] == 10


@dataclass(frozen=True)
class Piece:
    text: str


@dataclass(frozen=True)
class Finished:
    """The shape of grounded's ``Finished``."""

    model: str
    stop_reason: str
    input_tokens: int | None = None
    output_tokens: int | None = None


def test_a_streaming_generator_is_one_span_with_usage_from_its_last_item() -> None:
    @traced_llm(provider="anthropic")
    def stream(question: str, model: str = "claude-opus-5-5") -> Iterator[Piece | Finished]:
        yield Piece("Carbon frames are ")
        yield Piece("covered for 5 years.")
        yield Finished("claude-opus-5-5", "end_turn", 900, 40)

    with capture_spans(CONTENT_ON) as spans:
        items = list(stream("How long?"))
    assert len(items) == 3
    span = spans.one("chat claude-opus-5-5")
    a = attrs(span)
    assert a["gen_ai.request.stream"] is True
    assert a["gen_ai.usage.output_tokens"] == 40
    assert a["gen_ai.response.finish_reasons"] == ("end_turn",)
    text = a["gen_ai.output.messages"][0]["parts"][0]["content"]
    assert text == "Carbon frames are covered for 5 years."


def test_a_generators_span_is_not_current_while_its_caller_handles_an_item() -> None:
    @traced_llm(provider="anthropic", model="claude-opus-5-5")
    def stream() -> Iterator[str]:
        yield "a"
        yield "b"

    with capture_spans() as spans, traced_run("agent"):
        for _ in stream():
            with traced_step("handle item"):
                pass
    run = spans.one("invoke_agent agent")
    llm = spans.one("chat claude-opus-5-5")
    for step in spans.named("handle item"):
        assert step.parent is not None and run.context is not None
        assert step.parent.span_id == run.context.span_id
    assert llm.parent is not None and llm.parent.span_id == run.context.span_id


def test_a_stream_closed_early_is_interrupted_not_an_error() -> None:
    @traced_llm(provider="anthropic", model="claude-opus-5-5")
    def stream() -> Iterator[str]:
        yield "a"
        yield "b"

    with capture_spans() as spans:
        items = stream()
        next(items)
        items.close()  # type: ignore[attr-defined]
    span = spans.one("chat claude-opus-5-5")
    assert span.status.status_code is StatusCode.UNSET
    assert attrs(span)["gen_ai.response.finish_reasons"] == ("interrupted",)


def test_async_functions_and_async_generators_are_traced() -> None:
    @traced_llm(provider="anthropic")
    async def call(model: str) -> Any:
        await asyncio.sleep(0)
        return message(model=model)

    @traced_llm(provider="anthropic", model="claude-haiku-5-5")
    async def stream() -> AsyncIterator[Any]:
        yield Piece("x")
        yield Finished("claude-haiku-5-5", "end_turn", 100, 10)

    async def main() -> list[Any]:
        with traced_run("async agent"):
            await call("claude-sonnet-5-5")
            return [item async for item in stream()]

    with capture_spans() as spans:
        items = asyncio.run(main())
    assert len(items) == 2
    run = spans.one("invoke_agent async agent")
    for name in ("chat claude-sonnet-5-5", "chat claude-haiku-5-5"):
        span = spans.one(name)
        assert span.parent is not None and run.context is not None
        assert span.parent.span_id == run.context.span_id
    assert attrs(run)["agent_trace.llm.calls"] == 2


def test_a_response_reader_that_breaks_does_not_break_the_call() -> None:
    def broken(value: Any) -> LLMResponse:
        raise RuntimeError("reader bug")

    @traced_llm(provider="anthropic", response=broken)
    def call(model: str) -> str:
        return "the answer"

    with capture_spans() as spans:
        assert call("claude-opus-5-5") == "the answer"
    span = spans.one("chat claude-opus-5-5")
    assert span.status.status_code is StatusCode.UNSET
    assert "gen_ai.usage.input_tokens" not in attrs(span)


def test_the_model_comes_from_the_response_when_the_request_doesnt_say() -> None:
    @traced_llm(provider="anthropic")
    def call() -> Any:
        return message(model="claude-sonnet-5-5")

    with capture_spans() as spans:
        call()
    assert spans.spans[0].name == "chat claude-sonnet-5-5"


# ----------------------------------------------------------------------------- tool calls


@traced_tool(description="Look up an order by its number")
def get_order(order_id: str) -> dict[str, Any]:
    return {"order": order_id, "customer": {"email": corpus.EMAIL}}


def test_a_tool_call_is_an_internal_execute_tool_span() -> None:
    with capture_spans() as spans, tool_call_id("toolu_01"):
        assert get_order("QB-1042")["order"] == "QB-1042"
    span = spans.one("execute_tool get_order")
    assert span.kind is SpanKind.INTERNAL
    assert attrs(span) == {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "get_order",
        "gen_ai.tool.type": "function",
        "gen_ai.tool.description": "Look up an order by its number",
        "gen_ai.tool.call.id": "toolu_01",
        "agent_trace.attempt": 1,
    }


def test_content_is_not_recorded_by_default() -> None:
    with capture_spans() as spans:
        get_order("QB-1042")
        ask([{"role": "user", "content": f"I'm {corpus.NAME}"}], system="Be brief.")
    for span in spans.spans:
        for name in attrs(span):
            assert name not in {
                "gen_ai.tool.call.arguments",
                "gen_ai.tool.call.result",
                "gen_ai.input.messages",
                "gen_ai.output.messages",
                "gen_ai.system_instructions",
            }
        assert corpus.NAME not in str(attrs(span))


def test_with_content_on_arguments_and_results_are_recorded_and_redacted() -> None:
    with capture_spans(CONTENT_ON) as spans:
        get_order("QB-1042")
    a = attrs(spans.one("execute_tool get_order"))
    assert a["gen_ai.tool.call.arguments"] == {"order_id": "QB-1042"}
    assert a["gen_ai.tool.call.result"] == {
        "order": "QB-1042",
        "customer": {"email": "[REDACTED:email]"},
    }
    assert a["agent_trace.redactions"] == 1


def test_with_content_on_the_conversation_is_recorded_in_the_conventions_shape() -> None:
    messages = [
        {"role": "user", "content": "Where is QB-1042?"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "get_order", "input": {"id": "1"}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "shipped"}],
        },
    ]
    with capture_spans(CONTENT_ON) as spans:
        ask(messages, system="You are Quillbrook's assistant.")
    a = attrs(spans.one("chat claude-opus-5-5"))
    assert a["gen_ai.system_instructions"] == (
        {"type": "text", "content": "You are Quillbrook's assistant."},
    )
    sent = a["gen_ai.input.messages"]
    assert sent[0] == {"role": "user", "parts": ({"type": "text", "content": "Where is QB-1042?"},)}
    assert sent[1]["parts"][0]["type"] == "tool_call"
    assert sent[2]["parts"][0] == {
        "type": "tool_call_response",
        "id": "toolu_1",
        "response": "shipped",
    }
    out = a["gen_ai.output.messages"]
    assert out[0]["parts"][0] == {"type": "text", "content": "Hello."}


def test_the_tool_call_id_goes_to_the_next_tool_only() -> None:
    @traced_tool
    def inner() -> None:
        return None

    @traced_tool
    def outer() -> None:
        inner()

    with capture_spans() as spans, tool_call_id("toolu_9"):
        outer()
    assert attrs(spans.one("execute_tool outer"))["gen_ai.tool.call.id"] == "toolu_9"
    assert "gen_ai.tool.call.id" not in attrs(spans.one("execute_tool inner"))


# ----------------------------------------------------------------------------- nesting


def test_calls_nest_under_the_run_and_tools_under_the_tool_that_called_them() -> None:
    @traced_tool
    def lookup() -> str:
        return search()

    @traced_tool
    def search() -> str:
        return "found"

    with capture_spans() as spans, traced_run("support agent", description="Answers customers"):
        ask([{"role": "user", "content": "hi"}])
        lookup()
    run = spans.one("invoke_agent support agent")
    assert run.parent is None
    assert [s.name for s in spans.children(run)] == ["chat claude-opus-5-5", "execute_tool lookup"]
    assert [s.name for s in spans.children(spans.one("execute_tool lookup"))] == [
        "execute_tool search"
    ]
    assert len({s.context.trace_id for s in spans.spans if s.context}) == 1
    a = attrs(run)
    assert a["gen_ai.operation.name"] == "invoke_agent"
    assert a["gen_ai.agent.name"] == "support agent"
    assert a["gen_ai.agent.description"] == "Answers customers"


def test_threads_and_tasks_that_copy_the_context_keep_their_parent() -> None:
    @traced_tool
    def work(n: int) -> int:
        return n

    async def tasks() -> None:
        @traced_tool
        async def fetch(n: int) -> int:
            await asyncio.sleep(0)
            return n

        await asyncio.gather(fetch(1), fetch(2))

    with capture_spans() as spans, traced_run("parallel"):
        context = contextvars.copy_context()
        thread = threading.Thread(target=context.run, args=(work, 1))
        thread.start()
        thread.join()
        asyncio.run(tasks())
    run = spans.one("invoke_agent parallel")
    assert run.context is not None
    for span in spans.named("execute_tool work") + spans.named("execute_tool fetch"):
        assert span.parent is not None and span.parent.span_id == run.context.span_id
    assert attrs(run)["agent_trace.tool.calls"] == 3


def test_a_run_works_as_a_decorator_on_plain_and_async_functions() -> None:
    @traced_run("decorated")
    def plain() -> int:
        return 1

    @traced_run("decorated async", kind="workflow")
    async def asynchronous() -> int:
        return 2

    with capture_spans() as spans:
        assert plain() == 1
        assert asyncio.run(asynchronous()) == 2
        assert plain() == 1
    assert len(spans.named("invoke_agent decorated")) == 2
    assert attrs(spans.one("invoke_workflow decorated async"))["gen_ai.operation.name"] == (
        "invoke_workflow"
    )


# ----------------------------------------------------------------------------- errors


class Overloaded(Exception):
    status_code = 529


def test_an_exception_closes_the_span_as_an_error_and_is_raised_unchanged() -> None:
    error = Overloaded(f"overloaded; key {corpus.ANTHROPIC_KEY}")

    @traced_llm(provider="anthropic", model="claude-opus-5-5")
    def call() -> None:
        raise error

    with capture_spans() as spans, pytest.raises(Overloaded) as raised:
        call()
    assert raised.value is error
    span = spans.one("chat claude-opus-5-5")
    assert span.end_time is not None
    assert span.status.status_code is StatusCode.ERROR
    assert attrs(span)["error.type"] == "529"
    event = span.events[0]
    assert event.name == "exception"
    event_attrs = dict(event.attributes or {})
    assert corpus.ANTHROPIC_KEY not in str(event_attrs)
    assert "[REDACTED:anthropic_key]" in str(event_attrs["exception.message"])
    assert corpus.ANTHROPIC_KEY not in (span.status.description or "")


def test_an_exception_in_a_run_marks_the_run() -> None:
    with capture_spans() as spans, pytest.raises(ValueError), traced_run("failing"):
        raise ValueError("bad input")
    run = spans.one("invoke_agent failing")
    assert run.status.status_code is StatusCode.ERROR
    assert attrs(run)["error.type"] == "ValueError"


def test_error_types_name_the_status_or_the_class() -> None:
    assert error_type(Overloaded()) == "529"
    assert error_type(TimeoutError()) == "TimeoutError"
    assert error_type(KeyError("x")) == "KeyError"

    class ProviderError(Exception):
        status = 503

    assert error_type(ProviderError()) == "503"
    assert error_type(RuntimeError()) == "RuntimeError"


# ----------------------------------------------------------------------------- retries


def test_retries_are_sibling_spans_numbered_by_attempt() -> None:
    answers: list[Any] = [Overloaded("busy"), Overloaded("busy"), message()]

    @traced_llm(provider="anthropic", model="claude-opus-5-5")
    def call() -> Any:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    with capture_spans() as spans, traced_run("retrying"):
        for _ in range(3):
            try:
                call()
                break
            except Overloaded:
                continue
    run = spans.one("invoke_agent retrying")
    attempts = spans.children(run)
    assert [s.name for s in attempts] == ["chat claude-opus-5-5"] * 3
    assert [attrs(s)["agent_trace.attempt"] for s in attempts] == [1, 2, 3]
    assert [s.status.status_code for s in attempts] == [
        StatusCode.ERROR,
        StatusCode.ERROR,
        StatusCode.UNSET,
    ]
    assert attrs(run)["agent_trace.llm.calls"] == 3


def test_attempts_count_per_parent_and_per_model() -> None:
    with capture_spans() as spans:
        with traced_run("first"):
            ask([], model="claude-opus-5-5")
            ask([], model="claude-haiku-5-5")
        with traced_run("second"):
            ask([], model="claude-opus-5-5")
        ask([], model="claude-opus-5-5")
        ask([], model="claude-opus-5-5")
    numbers = [attrs(s)["agent_trace.attempt"] for s in spans.spans if s.name.startswith("chat")]
    assert numbers == [1, 1, 1, 1, 1]


# ----------------------------------------------------------------------------- runs


def test_a_run_adds_up_its_calls_nested_runs_included() -> None:
    with capture_spans() as spans, traced_run("outer"):
        ask([], model="claude-opus-5-5")  # $0.002 each, 1,200 in, 50 out
        with traced_run("inner"):
            ask([], model="claude-opus-5-5")
        get_order("QB-1")
    outer = attrs(spans.one("invoke_agent outer"))
    inner = attrs(spans.one("invoke_agent inner"))
    assert inner["agent_trace.llm.calls"] == 1
    assert outer["agent_trace.llm.calls"] == 2
    assert outer["agent_trace.tool.calls"] == 1
    assert outer["gen_ai.usage.input_tokens"] == 2400
    assert outer["gen_ai.usage.output_tokens"] == 100
    assert outer["agent_trace.cost.usd"] == pytest.approx(0.004)


def test_a_workflow_has_no_usage_totals_and_unpriced_calls_are_noted() -> None:
    @traced_llm(provider="simulated", model="sim")
    def call() -> RouterCompletion:
        return RouterCompletion("hi", "stop", RouterUsage(10, 3), "sim")

    with capture_spans() as spans, traced_run("router", kind="workflow"):
        call()
    a = attrs(spans.one("invoke_workflow router"))
    assert "gen_ai.usage.input_tokens" not in a
    assert "agent_trace.cost.usd" not in a
    assert a["agent_trace.cost.assumed"] == (
        "1 model call(s) had no price and are not in the cost",
    )


def test_the_conversation_id_is_passed_to_every_span_inside() -> None:
    with capture_spans() as spans, traced_run("chat", conversation_id="conv_7"):
        ask([])
        get_order("QB-1")
    for span in spans.spans:
        assert attrs(span)["gen_ai.conversation.id"] == "conv_7"


def test_no_conversation_id_is_invented() -> None:
    with capture_spans() as spans, traced_run("chat"):
        ask([])
    assert all("gen_ai.conversation.id" not in attrs(s) for s in spans.spans)


# ----------------------------------------------------------------------------- retrieval, steps


@dataclass(frozen=True)
class Passage:
    id: int
    text: str


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


@traced_retrieval
def search(query: str, k: int = 5) -> list[Hit]:
    return [Hit(Passage(7, "Carbon frames: 5 years"), 0.81), Hit(Passage(3, "Steel"), 0.42)]


def test_a_retrieval_records_top_k_and_how_many_came_back() -> None:
    with capture_spans() as spans:
        search("carbon frame warranty", k=3)
    a = attrs(spans.one("retrieval"))
    assert a == {
        "gen_ai.operation.name": "retrieval",
        "gen_ai.retrieval.top_k": 3,
        "agent_trace.retrieval.returned": 2,
    }


def test_a_retrievals_query_and_documents_need_content_on() -> None:
    with capture_spans(CONTENT_ON) as spans:
        search("carbon frame warranty")
    a = attrs(spans.one("retrieval"))
    assert a["gen_ai.retrieval.query.text"] == "carbon frame warranty"
    assert a["gen_ai.retrieval.documents"] == ({"id": 7, "score": 0.81}, {"id": 3, "score": 0.42})


def test_a_step_is_a_plain_span_as_a_block_or_a_decorator() -> None:
    @traced_step("verify", checker="overlap")
    def verify() -> str:
        return "ok"

    with capture_spans() as spans:
        with traced_step("plan"):
            pass
        assert verify() == "ok"
    assert attrs(spans.one("verify")) == {"checker": "overlap"}
    assert spans.one("plan").kind is SpanKind.INTERNAL


# ----------------------------------------------------------------------------- sampling


def test_a_trace_sampled_out_records_nothing_and_changes_nothing() -> None:
    unsampled = TracerProvider(sampler=ALWAYS_OFF)
    with capture_spans(provider=unsampled) as spans, traced_run("unsampled"):
        result = ask([])
        order = get_order("QB-1")
    assert spans.spans == []
    assert result.usage.output_tokens == 50
    assert order["order"] == "QB-1"


def test_a_step_decorating_a_generator_lasts_until_the_generator_ends() -> None:
    @traced_step("stream passages")
    def passages() -> Iterator[int]:
        yield 1
        with traced_step("inside"):
            pass
        yield 2

    with capture_spans() as spans:
        assert list(passages()) == [1, 2]
    outer = spans.one("stream passages")
    inner = spans.one("inside")
    assert inner.parent is not None and outer.context is not None
    assert inner.parent.span_id == outer.context.span_id
    assert outer.end_time is not None and inner.end_time is not None
    assert outer.end_time >= inner.end_time


def test_a_run_refuses_to_decorate_a_generator_and_says_how_to_use_it() -> None:
    def answer() -> Iterator[int]:
        yield 1

    with pytest.raises(TypeError, match="with-block"):
        traced_run("streaming agent")(answer)
