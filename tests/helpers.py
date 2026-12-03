"""Shared test helpers: Claude responses written by hand in the documented shape, never recorded."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import anthropic
import httpx2
from anthropic.types import Message


def message_json(
    text: str = "Hello.",
    *,
    model: str = "claude-opus-5-5",
    input_tokens: int = 1200,
    output_tokens: int = 80,
    cache_read: int = 0,
    cache_write: int = 0,
    stop_reason: str = "end_turn",
    tool_use: dict[str, Any] | None = None,
    message_id: str = "msg_test_01",
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    if tool_use is not None:
        content.append({"type": "tool_use", **tool_use})
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_write,
        },
    }


def message(**fields: Any) -> Message:
    return Message.model_validate(message_json(**fields))


def sdk_client(
    respond: Callable[[dict[str, Any]], tuple[int, dict[str, Any]]],
    seen: list[dict[str, Any]] | None = None,
    **options: Any,
) -> anthropic.Anthropic:
    """The real SDK, over a transport that answers from ``respond`` instead of the network."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        if seen is not None:
            seen.append(body)
        status, payload = respond(body)
        return httpx2.Response(status, json=payload, headers={"request-id": "req_test"})

    return anthropic.Anthropic(
        api_key="test-key-not-real",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
        **options,
    )
