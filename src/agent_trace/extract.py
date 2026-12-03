"""Reading what a model call asked for and what came back, from ordinary Python values.

``@traced_llm`` sees two things: the arguments the decorated function was called with, and what it
returned (or yielded). This module turns those into an ``LLMRequest`` and an ``LLMResponse`` by
their shape, with no import of any provider's SDK:

- arguments named like the Messages API or Chat Completions: ``model``, ``max_tokens``,
  ``temperature``, ``top_p``, ``top_k``, ``stop_sequences`` or ``stop``, ``output_config.effort``
  (or ``effort``, ``reasoning_effort``), ``stream``, ``system``, ``messages``;
- a Claude ``Message`` (an SDK object or its JSON): ``usage.input_tokens``, the cache counts,
  ``stop_reason``, ``model``, ``id``, ``content``;
- an OpenAI-style completion: ``usage.prompt_tokens``, ``choices[].finish_reason``;
- anything with ``usage.input_tokens`` and ``usage.output_tokens`` (llm-router's ``Completion``),
  or with ``input_tokens`` and ``output_tokens`` of its own (grounded's ``Finished``);
- an ``LLMResponse``, for code that wants to say it outright.

For anything else, pass ``request=`` or ``response=`` to the decorator.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from agent_trace.cost import Usage

_MAX_DEPTH = 8
_MAX_ITEMS = 200


class LLMRequest(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    model: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    stop_sequences: tuple[str, ...] | None = None
    reasoning_level: str | None = None
    stream: bool | None = None
    #: Content, recorded only when content capture is on.
    system: Any = None
    messages: Any = None


class LLMResponse(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    model: str | None = None
    id: str | None = None
    finish_reasons: tuple[str, ...] | None = None
    usage: Usage | None = None
    #: Which provider's shape it was read from, when that tells us (``anthropic``, ``openai``).
    provider: str | None = None
    #: Content in the conventions' output-messages shape, recorded only when capture is on.
    output: Any = None

    def merged(self, later: LLMResponse) -> LLMResponse:
        """This response with every field ``later`` knows replaced. For streams."""
        known = {k: v for k, v in later.model_dump(exclude_unset=True).items() if v is not None}
        if later.usage is not None:
            known["usage"] = later.usage
        return self.model_copy(update=known)


def get(value: Any, name: str) -> Any:
    """``value[name]`` for a mapping, ``value.name`` for anything else, ``None`` if missing."""
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _float(value: Any) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return None


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


# ----------------------------------------------------------------------------- requests


def read_request(arguments: Mapping[str, Any]) -> LLMRequest:
    stop = arguments.get("stop_sequences", arguments.get("stop"))
    if isinstance(stop, str):
        stop = (stop,)
    stops = tuple(s for s in stop if isinstance(s, str)) if isinstance(stop, Sequence) else None
    output_config = arguments.get("output_config")
    effort = (
        get(output_config, "effort") or arguments.get("effort") or arguments.get("reasoning_effort")
    )
    stream = arguments.get("stream")
    return LLMRequest(
        model=_str(arguments.get("model")),
        max_tokens=_int(arguments.get("max_tokens", arguments.get("max_completion_tokens"))),
        temperature=_float(arguments.get("temperature")),
        top_p=_float(arguments.get("top_p")),
        top_k=_int(arguments.get("top_k")),
        stop_sequences=stops or None,
        reasoning_level=_str(effort),
        stream=stream if isinstance(stream, bool) else None,
        system=arguments.get("system"),
        messages=arguments.get("messages"),
    )


# ----------------------------------------------------------------------------- responses


def read_response(value: Any) -> LLMResponse | None:
    """What a model call returned, if it has a shape we know; otherwise ``None``."""
    if value is None or isinstance(value, str | bytes | int | float | bool):
        return None
    if isinstance(value, LLMResponse):
        return value
    usage = get(value, "usage")
    if usage is not None:
        if get(usage, "prompt_tokens") is not None or get(value, "choices") is not None:
            return _openai(value, usage)
        if get(usage, "input_tokens") is not None or get(usage, "output_tokens") is not None:
            if get(value, "stop_reason") is not None or get(value, "content") is not None:
                return _anthropic(value, usage)
            return _generic(value, usage)
    if _has(value, "input_tokens") and _has(value, "output_tokens"):
        return _flat(value)
    return None


def _has(value: Any, name: str) -> bool:
    return name in value if isinstance(value, Mapping) else hasattr(value, name)


def anthropic_usage(usage: Any) -> Usage:
    """Claude's usage in the conventions' terms: total input includes the cache counts."""
    plain = _int(get(usage, "input_tokens")) or 0
    read = _int(get(usage, "cache_read_input_tokens")) or 0
    write = _int(get(usage, "cache_creation_input_tokens")) or 0
    split = get(usage, "cache_creation")
    write_5m = _int(get(split, "ephemeral_5m_input_tokens")) if split is not None else None
    write_1h = _int(get(split, "ephemeral_1h_input_tokens")) if split is not None else None
    return Usage(
        input_tokens=plain + read + write,
        output_tokens=_int(get(usage, "output_tokens")) or 0,
        cache_read_tokens=read,
        cache_write_tokens=write,
        cache_write_5m_tokens=write_5m,
        cache_write_1h_tokens=write_1h,
    )


def _anthropic(message: Any, usage: Any) -> LLMResponse:
    stop = _str(get(message, "stop_reason"))
    content = get(message, "content")
    parts = [_anthropic_part(block) for block in content] if isinstance(content, list) else []
    output = [{"role": "assistant", "parts": parts}] if parts else None
    return LLMResponse(
        model=_str(get(message, "model")),
        id=_str(get(message, "id")),
        finish_reasons=(stop,) if stop else None,
        usage=anthropic_usage(usage),
        provider="anthropic",
        output=output,
    )


def _openai(completion: Any, usage: Any) -> LLMResponse:
    choices = get(completion, "choices")
    reasons: list[str] = []
    output: list[dict[str, Any]] = []
    if isinstance(choices, Sequence):
        for choice in choices:
            reason = _str(get(choice, "finish_reason"))
            if reason:
                reasons.append(reason)
            message = get(choice, "message")
            text = _str(get(message, "content"))
            if text:
                output.append({"role": "assistant", "parts": [{"type": "text", "content": text}]})
    details = get(usage, "prompt_tokens_details")
    cached = _int(get(details, "cached_tokens")) or 0
    return LLMResponse(
        model=_str(get(completion, "model")),
        id=_str(get(completion, "id")),
        finish_reasons=tuple(reasons) or None,
        usage=Usage(
            input_tokens=_int(get(usage, "prompt_tokens")) or 0,
            output_tokens=_int(get(usage, "completion_tokens")) or 0,
            cache_read_tokens=cached,
        ),
        provider="openai",
        output=output or None,
    )


def _generic(value: Any, usage: Any) -> LLMResponse:
    reason = _str(get(value, "finish_reason")) or _str(get(value, "stop_reason"))
    text = _str(get(value, "text"))
    return LLMResponse(
        model=_str(get(value, "model")),
        id=_str(get(value, "id")),
        finish_reasons=(reason,) if reason else None,
        usage=Usage(
            input_tokens=_int(get(usage, "input_tokens")) or 0,
            output_tokens=_int(get(usage, "output_tokens")) or 0,
        ),
        output=_text_output(text),
    )


def _flat(value: Any) -> LLMResponse:
    reason = _str(get(value, "stop_reason")) or _str(get(value, "finish_reason"))
    inputs, outputs = _int(get(value, "input_tokens")), _int(get(value, "output_tokens"))
    usage = None
    if inputs is not None or outputs is not None:
        usage = Usage(input_tokens=inputs or 0, output_tokens=outputs or 0)
    return LLMResponse(
        model=_str(get(value, "model")),
        id=_str(get(value, "id")),
        finish_reasons=(reason,) if reason else None,
        usage=usage,
    )


def _text_output(text: str | None) -> list[dict[str, Any]] | None:
    if not text:
        return None
    return [{"role": "assistant", "parts": [{"type": "text", "content": text}]}]


# ----------------------------------------------------------------------------- content shapes
# The conventions' message shape: {"role": ..., "parts": [{"type": "text", "content": ...}, ...]}.


def _anthropic_part(block: Any) -> dict[str, Any]:
    kind = get(block, "type")
    if kind == "text":
        return {"type": "text", "content": get(block, "text") or ""}
    if kind == "tool_use":
        return {
            "type": "tool_call",
            "id": get(block, "id"),
            "name": get(block, "name"),
            "arguments": plain(get(block, "input")),
        }
    if kind == "tool_result":
        return {
            "type": "tool_call_response",
            "id": get(block, "tool_use_id"),
            "response": plain(get(block, "content")),
        }
    if kind == "thinking":
        return {"type": "reasoning", "content": get(block, "thinking") or ""}
    # Images and documents are recorded as their type only, never their data.
    return {"type": str(kind or "unknown")}


def input_messages(messages: Any) -> list[dict[str, Any]] | None:
    """Request messages (Messages API, Chat Completions or role/content objects) as parts."""
    if not isinstance(messages, Sequence) or isinstance(messages, str):
        return None
    out = []
    for message in messages[:_MAX_ITEMS]:
        role = get(message, "role")
        content = get(message, "content")
        if isinstance(content, str):
            parts = [{"type": "text", "content": content}]
        elif isinstance(content, Sequence):
            parts = [_anthropic_part(block) for block in content[:_MAX_ITEMS]]
        else:
            parts = []
        out.append({"role": str(role or "user"), "parts": parts})
    return out


def system_instructions(system: Any) -> list[dict[str, Any]] | None:
    if isinstance(system, str):
        return [{"type": "text", "content": system}] if system else None
    if isinstance(system, Sequence):
        return [{"type": "text", "content": get(b, "text") or ""} for b in system[:_MAX_ITEMS]]
    return None


def plain(value: Any, depth: int = 0) -> Any:
    """A JSON-like copy of ``value`` that a span attribute can hold.

    Dataclasses and Pydantic models become mappings, other objects their ``str()``. Deep or long
    structures are cut, so one huge tool result can't blow up a span.
    """
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if depth >= _MAX_DEPTH:
        return f"<{type(value).__name__}>"
    if isinstance(value, bytes | bytearray):
        return f"<{len(value)} bytes>"
    if isinstance(value, BaseModel):
        return plain(value.model_dump(mode="json"), depth + 1)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
        return plain(fields, depth + 1)
    if isinstance(value, Mapping):
        items = list(value.items())[:_MAX_ITEMS]
        return {str(k): plain(v, depth + 1) for k, v in items}
    if isinstance(value, list | tuple | set | frozenset):
        return [plain(v, depth + 1) for v in list(value)[:_MAX_ITEMS]]
    return str(value)
