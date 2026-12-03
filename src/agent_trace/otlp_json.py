"""OTLP/JSON: the JSON form of OpenTelemetry's export request, as Pydantic models.

One ``TracesData`` is what an OTLP/HTTP exporter would POST to ``/v1/traces`` with
``Content-Type: application/json``, and what the OpenTelemetry Collector's file exporter writes, one
per line. agent-trace's file exporter writes the same lines, so a file from either one opens in the
viewer, and any line can be sent to a collector as it is.

The OTLP/JSON rules followed here (opentelemetry.io/docs/specs/otlp/#json-protobuf-encoding):
field names in lowerCamelCase; trace and span ids as lowercase hex, not base64; 64-bit integers
(times in nanoseconds, ``intValue``) as decimal strings; enums (span kind, status code) as
integers; bytes as base64.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

#: SDK span kinds are numbered from INTERNAL = 0; OTLP's from UNSPECIFIED = 0, INTERNAL = 1.
KIND_NAMES = {
    0: "unspecified",
    1: "internal",
    2: "server",
    3: "client",
    4: "producer",
    5: "consumer",
}
STATUS_NAMES = {0: "unset", 1: "ok", 2: "error"}


class _Model(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")


class AnyValue(_Model):
    string_value: str | None = None
    bool_value: bool | None = None
    int_value: int | str | None = None
    double_value: float | None = None
    bytes_value: str | None = None
    array_value: ArrayValue | None = None
    kvlist_value: KeyValueList | None = None


class ArrayValue(_Model):
    values: list[AnyValue] = Field(default_factory=list)


class KeyValue(_Model):
    key: str
    value: AnyValue = Field(default_factory=AnyValue)


class KeyValueList(_Model):
    values: list[KeyValue] = Field(default_factory=list)


class Status(_Model):
    code: int = 0
    message: str | None = None


class Event(_Model):
    time_unix_nano: str
    name: str
    attributes: list[KeyValue] = Field(default_factory=list)


class Link(_Model):
    trace_id: str
    span_id: str
    attributes: list[KeyValue] = Field(default_factory=list)


class Span(_Model):
    trace_id: str
    span_id: str
    parent_span_id: str = ""
    name: str
    kind: int = 0
    start_time_unix_nano: str
    end_time_unix_nano: str
    attributes: list[KeyValue] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    links: list[Link] = Field(default_factory=list)
    status: Status = Field(default_factory=Status)


class Scope(_Model):
    name: str = ""
    version: str | None = None


class ScopeSpans(_Model):
    scope: Scope = Field(default_factory=Scope)
    spans: list[Span] = Field(default_factory=list)


class Resource(_Model):
    attributes: list[KeyValue] = Field(default_factory=list)


class ResourceSpans(_Model):
    resource: Resource = Field(default_factory=Resource)
    scope_spans: list[ScopeSpans] = Field(default_factory=list)


class TracesData(_Model):
    resource_spans: list[ResourceSpans] = Field(default_factory=list)

    def to_json(self) -> str:
        """One line of OTLP/JSON, UTF-8, no ASCII escapes."""
        data = self.model_dump(by_alias=True, exclude_none=True)
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


# ----------------------------------------------------------------------------- Python -> OTLP


def any_value(value: Any) -> AnyValue:
    if isinstance(value, bool):
        return AnyValue(bool_value=value)
    if isinstance(value, int):
        return AnyValue(int_value=str(value))
    if isinstance(value, float):
        return AnyValue(double_value=value)
    if isinstance(value, str):
        return AnyValue(string_value=value)
    if isinstance(value, bytes | bytearray):
        return AnyValue(bytes_value=base64.b64encode(bytes(value)).decode("ascii"))
    if isinstance(value, Mapping):
        return AnyValue(kvlist_value=KeyValueList(values=key_values(value)))
    if isinstance(value, Sequence):
        return AnyValue(array_value=ArrayValue(values=[any_value(v) for v in value]))
    if value is None:
        return AnyValue()
    return AnyValue(string_value=str(value))


def key_values(attributes: Mapping[str, Any] | None) -> list[KeyValue]:
    return [KeyValue(key=str(k), value=any_value(v)) for k, v in (attributes or {}).items()]


def _hex(number: int, width: int) -> str:
    return format(number, f"0{width}x")


def encode_span(span: ReadableSpan) -> Span:
    context = span.context
    if context is None:
        raise ValueError(f"span {span.name!r} has no context")
    return Span(
        trace_id=_hex(context.trace_id, 32),
        span_id=_hex(context.span_id, 16),
        parent_span_id=_hex(span.parent.span_id, 16) if span.parent else "",
        name=span.name,
        kind=span.kind.value + 1,
        start_time_unix_nano=str(span.start_time or 0),
        end_time_unix_nano=str(span.end_time or span.start_time or 0),
        attributes=key_values(span.attributes),
        events=[
            Event(time_unix_nano=str(e.timestamp), name=e.name, attributes=key_values(e.attributes))
            for e in span.events
        ],
        links=[
            Link(
                trace_id=_hex(link.context.trace_id, 32),
                span_id=_hex(link.context.span_id, 16),
                attributes=key_values(link.attributes),
            )
            for link in span.links
        ],
        status=Status(code=span.status.status_code.value, message=span.status.description),
    )


def encode(spans: Iterable[ReadableSpan]) -> TracesData:
    """Group spans by resource and by instrumentation scope, as an export request does."""
    resources: dict[tuple[tuple[str, str], ...], tuple[Resource, dict[tuple[str, str], ScopeSpans]]]
    resources = {}
    for span in spans:
        attributes = dict(span.resource.attributes)
        resource_key = tuple(sorted((k, repr(v)) for k, v in attributes.items()))
        if resource_key not in resources:
            resources[resource_key] = (Resource(attributes=key_values(attributes)), {})
        scopes = resources[resource_key][1]
        scope = span.instrumentation_scope
        scope_key = (scope.name, scope.version or "") if scope else ("", "")
        if scope_key not in scopes:
            scopes[scope_key] = ScopeSpans(
                scope=Scope(name=scope_key[0], version=scope_key[1] or None)
            )
        scopes[scope_key].spans.append(encode_span(span))
    return TracesData(
        resource_spans=[
            ResourceSpans(resource=resource, scope_spans=list(scopes.values()))
            for resource, scopes in resources.values()
        ]
    )


# ----------------------------------------------------------------------------- OTLP -> Python


def python_value(value: AnyValue) -> Any:
    if value.string_value is not None:
        return value.string_value
    if value.bool_value is not None:
        return value.bool_value
    if value.int_value is not None:
        return int(value.int_value)
    if value.double_value is not None:
        return value.double_value
    if value.bytes_value is not None:
        return base64.b64decode(value.bytes_value)
    if value.array_value is not None:
        return [python_value(v) for v in value.array_value.values]
    if value.kvlist_value is not None:
        return {kv.key: python_value(kv.value) for kv in value.kvlist_value.values}
    return None


def attribute_dict(values: Sequence[KeyValue]) -> dict[str, Any]:
    return {kv.key: python_value(kv.value) for kv in values}


def _request(document: str) -> TracesData:
    """One export request. Jaeger's query API (``/api/v3/traces``) returns the same OTLP/JSON
    inside a ``result`` field, so that is unwrapped."""
    data = json.loads(document)
    if isinstance(data, dict) and "resourceSpans" not in data and "result" in data:
        data = data["result"]
    return TracesData.model_validate(data)


def read_lines(text: str) -> Iterator[TracesData]:
    """Every export request in a file: one JSON document, or one per line (JSON lines)."""
    stripped = text.strip()
    if not stripped:
        return
    try:
        whole = _request(stripped)
    except ValueError:
        if "\n" not in stripped:
            raise
    else:
        yield whole
        return
    for line in stripped.splitlines():
        if line.strip():
            yield _request(line)
