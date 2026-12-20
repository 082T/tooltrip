"""OpenTelemetry JSON trace adapter.

Loads a :class:`~tooltrip.Trace` from an OTEL JSON export of agent tool
spans. Expects the canonical OTEL span-tree shape: a top-level dict (or
a list of them) with ``resourceSpans → scopeSpans → spans``, where each
span is a dict carrying ``spanId``, ``name``, ``attributes``, and
``events``.

tooltrip maps OTEL spans to :class:`~tooltrip.TraceStep` instances via
GenAI semantic-convention attribute names (``gen_ai.tool.name``,
``gen_ai.tool.arguments``, ``gen_ai.tool.response``). Non-tool spans
are skipped.

Scope
-----
v0.1 supports the canonical JSON export produced by
``opentelemetry-sdk``'s ``ConsoleSpanExporter`` (and compatible
libraries). Binary protobuf exports are out of scope — convert first.
See the ``parse_span`` entry point if you need to feed tooltrip spans
assembled by hand.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tooltrip.exceptions import TraceParseError
from tooltrip.types import JsonValue, ToolCall, ToolResponse, Trace, TraceStep

# GenAI semantic-convention attribute names (OTel GenAI 0.x).
_ATTR_TOOL_NAME = "gen_ai.tool.name"
_ATTR_TOOL_ARGS = "gen_ai.tool.arguments"
_ATTR_TOOL_RESPONSE = "gen_ai.tool.response"
_ATTR_TOOL_STATUS = "gen_ai.tool.status"
_ATTR_TOOL_IS_ERROR = "gen_ai.tool.is_error"


def load_otel(
    path: str | Path,
    *,
    trace_id: str | None = None,
) -> Trace:
    """Load a tooltrip Trace from an OTEL JSON export.

    Parameters
    ----------
    path
        Path to the OTEL JSON file. The top-level value may be either
        the single-trace dict shape (``{"resourceSpans": [...]}``) or a
        list of such dicts (multiple traces concatenated).
    trace_id
        Optional id to attach to the returned Trace. If ``None``, uses
        the OTEL ``traceId`` of the first tool span found.

    Returns
    -------
    Trace
        Tool-span steps in span-start-time order.

    Raises
    ------
    TraceParseError
        On unreadable files, unparseable JSON, or missing required
        attributes on a tool span.

    Examples
    --------
    >>> from tooltrip.adapters.otel import load_otel
    >>> # trace = load_otel("otel_export.json")
    """
    p = Path(path)
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise TraceParseError(f"Could not read {p}: {exc}") from exc
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TraceParseError(f"{p}: invalid JSON: {exc.msg}") from exc

    span_items = _collect_spans(doc, path=p)
    tool_spans = [s for s in span_items if _ATTR_TOOL_NAME in _attrs(s)]
    tool_spans.sort(key=_start_time_nanos)

    steps: list[TraceStep] = []
    for span in tool_spans:
        steps.append(_span_to_step(span, path=p))

    resolved_trace_id = trace_id
    if resolved_trace_id is None and tool_spans:
        tid = tool_spans[0].get("traceId")
        if isinstance(tid, str):
            resolved_trace_id = tid

    return Trace(steps=tuple(steps), trace_id=resolved_trace_id)


def _collect_spans(doc: Any, *, path: Path) -> list[dict[str, Any]]:
    """Flatten the OTEL resourceSpans → scopeSpans → spans tree."""
    traces = doc if isinstance(doc, list) else [doc]
    if not all(isinstance(t, dict) for t in traces):
        raise TraceParseError(f"{path}: top-level must be dict or list of dicts.")
    spans: list[dict[str, Any]] = []
    for trace in traces:
        for resource_span in trace.get("resourceSpans", []):
            if not isinstance(resource_span, dict):
                continue
            for scope_span in resource_span.get("scopeSpans", []):
                if not isinstance(scope_span, dict):
                    continue
                for span in scope_span.get("spans", []):
                    if isinstance(span, dict):
                        spans.append(span)
    return spans


def _attrs(span: dict[str, Any]) -> dict[str, Any]:
    """Return span attributes as a flat ``name → value`` dict.

    OTEL JSON encodes attributes as ``[{"key": "...", "value": {...}}]``
    with a typed-value wrapper (``stringValue``, ``intValue``, etc.).
    """
    out: dict[str, Any] = {}
    for item in span.get("attributes", []):
        if not isinstance(item, dict):
            continue
        key = item.get("key")
        value = item.get("value")
        if not isinstance(key, str):
            continue
        out[key] = _unwrap_value(value)
    return out


def _unwrap_value(wrapped: Any) -> Any:
    """Unwrap an OTEL typed-value dict to a plain Python value."""
    if not isinstance(wrapped, dict):
        return wrapped
    for candidate in ("stringValue", "intValue", "doubleValue", "boolValue"):
        if candidate in wrapped:
            return wrapped[candidate]
    if "arrayValue" in wrapped:
        values = wrapped["arrayValue"].get("values", [])
        return [_unwrap_value(v) for v in values]
    if "kvlistValue" in wrapped:
        return {
            kv.get("key"): _unwrap_value(kv.get("value"))
            for kv in wrapped["kvlistValue"].get("values", [])
            if isinstance(kv, dict) and isinstance(kv.get("key"), str)
        }
    return wrapped


def _start_time_nanos(span: dict[str, Any]) -> int:
    raw = span.get("startTimeUnixNano", 0)
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        try:
            return int(raw)
        except ValueError:
            return 0
    return 0


def _span_to_step(span: dict[str, Any], *, path: Path) -> TraceStep:
    attrs = _attrs(span)
    tool = attrs.get(_ATTR_TOOL_NAME)
    if not isinstance(tool, str):
        raise TraceParseError(
            f"{path}: tool span missing or non-string {_ATTR_TOOL_NAME!r} attribute."
        )

    span_id = span.get("spanId")
    if not isinstance(span_id, str) or not span_id:
        raise TraceParseError(f"{path}: tool span missing `spanId`.")

    arguments = _parse_json_attribute(attrs.get(_ATTR_TOOL_ARGS), default={})
    if not isinstance(arguments, dict):
        raise TraceParseError(
            f"{path}:{span_id}: {_ATTR_TOOL_ARGS!r} did not decode to a JSON object."
        )

    response_content = _parse_json_attribute(attrs.get(_ATTR_TOOL_RESPONSE), default=None)
    status = attrs.get(_ATTR_TOOL_STATUS)
    status_str = status if isinstance(status, str) else None
    is_error = bool(attrs.get(_ATTR_TOOL_IS_ERROR, False))

    call = ToolCall(
        call_id=span_id,
        tool=tool,
        arguments=arguments,
    )
    response = ToolResponse(
        call_id=span_id,
        content=response_content,
        status=status_str,
        is_error=is_error,
    )
    return TraceStep(call=call, response=response)


def _parse_json_attribute(value: Any, *, default: JsonValue) -> JsonValue:
    """OTEL attributes may encode JSON payloads as strings; decode if so.

    Hostile exports can embed pathologically-deep JSON inside a string
    attribute; ``json.loads`` raises ``RecursionError`` past CPython's
    default recursion limit. Treat it like a decode failure and pass the
    raw string through — the invariants downstream can inspect it as-is
    without crashing the harness.
    """
    if value is None:
        return default
    if isinstance(value, str):
        try:
            return json.loads(value)  # type: ignore[no-any-return]
        except (json.JSONDecodeError, RecursionError):
            return value
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, dict):
        return {k: _parse_json_attribute(v, default=None) for k, v in value.items()}
    if isinstance(value, list):
        return [_parse_json_attribute(item, default=None) for item in value]
    return default


__all__ = ["load_otel"]
