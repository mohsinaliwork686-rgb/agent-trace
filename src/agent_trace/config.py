"""What agent-trace records: content capture, redaction and size limits.

Content (prompts, model outputs, tool arguments and results, retrieval queries) is **off** by
default. It comes on with ``configure(capture_content=True)``, or with the GenAI conventions' own
switch, ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT=SPAN_ONLY`` (or ``SPAN_AND_EVENT``; agent-trace
writes no events, so both mean "on spans"). Any other value, or none, means no content, as the
conventions require.

When content is on, it is redacted before it is set on a span. Turning redaction off is a second,
separate choice: ``redact=False``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from pydantic import BaseModel, ConfigDict, Field

CAPTURE_ENV = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT"
_CAPTURE_ON = {"SPAN_ONLY", "SPAN_AND_EVENT"}


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    #: Record prompts, outputs, tool arguments and results on spans.
    capture_content: bool = False
    #: Mask secrets and personal data in captured content and in exception messages.
    redact: bool = True
    #: Longer strings are cut to this many characters, with the cut marked.
    max_content_chars: int = Field(default=4000, ge=64)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        return cls(capture_content=capture_from_env(env if env is not None else os.environ))


def capture_from_env(env: Mapping[str, str]) -> bool:
    """The conventions' switch, read case-insensitively. Unknown values mean no content."""
    return env.get(CAPTURE_ENV, "").strip().upper() in _CAPTURE_ON


_explicit: Settings | None = None
_from_env: Settings | None = None


def current() -> Settings:
    """The settings in force: those given to ``configure()``, else the environment's."""
    global _from_env
    if _explicit is not None:
        return _explicit
    if _from_env is None:
        _from_env = Settings.from_env()
    return _from_env


def set_settings(settings: Settings | None) -> None:
    """Use these settings from now on. ``None`` goes back to reading the environment."""
    global _explicit, _from_env
    _explicit = settings
    _from_env = None


@contextmanager
def use_settings(settings: Settings) -> Iterator[Settings]:
    """These settings inside the block only. For tests."""
    global _explicit
    before = _explicit
    _explicit = settings
    try:
        yield settings
    finally:
        _explicit = before
