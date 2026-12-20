"""Plain JSONL adapter.

The simplest way to get a trace into tooltrip: one call/response pair
per line, flat object shape. Not tied to any agent framework — intended
for users who already have their own logging pipeline and just need a
canonical serialization.

Line schema
-----------
Each line is a JSON object with the following keys (``*`` = required)::

    call_id*          str
    tool*             str
    arguments         object  (default: {})
    response_content  JsonValue  (default: null)
    response_status   str | null  (default: null)
    response_is_error bool  (default: false)
    timestamp         str (ISO 8601) | null  (default: null)
    call_metadata     object  (default: {})
    response_metadata object  (default: {})
    agent_text_after  str | null  (default: null)

Unknown fields raise :class:`~tooltrip.exceptions.TraceParseError` so
typos don't silently drop data.

The flat format carries one ``timestamp`` per step; it attaches to the
call. :class:`~tooltrip.ToolResponse` timestamps are not preserved by
this adapter — use a richer format (future ``inspect_ai`` adapter) if
call-vs-response timing asymmetry matters.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from tooltrip.exceptions import TraceParseError
from tooltrip.types import JsonValue, ToolCall, ToolResponse, Trace, TraceStep

_ALLOWED_FIELDS = frozenset(
    {
        "call_id",
        "tool",
        "arguments",
        "response_content",
        "response_status",
        "response_is_error",
        "timestamp",
        "call_metadata",
        "response_metadata",
        "agent_text_after",
    }
)
_REQUIRED_FIELDS = frozenset({"call_id", "tool"})


def load_jsonl(
    path: str | Path,
    *,
    trace_id: str | None = None,
    trace_metadata: dict[str, JsonValue] | None = None,
) -> Trace:
    """Load a :class:`~tooltrip.Trace` from a JSONL file.

    Parameters
    ----------
    path
        Path to the JSONL file. One step per line.
    trace_id
        Optional trace id to attach to the returned Trace.
    trace_metadata
        Optional metadata to attach to the returned Trace.

    Returns
    -------
    Trace
        Steps in file order.

    Raises
    ------
    TraceParseError
        If any line is not valid JSON, lacks a required field, or
        carries an unknown field.

    Examples
    --------
    >>> from tooltrip.adapters.plain import load_jsonl, save_jsonl
    >>> from tooltrip.types import ToolCall, ToolResponse, Trace, TraceStep
    >>> import tempfile, os
    >>> trace = Trace(
    ...     trace_id="demo",
    ...     steps=(
    ...         TraceStep(
    ...             call=ToolCall(call_id="c1", tool="search", arguments={"q": "hi"}),
    ...             response=ToolResponse(call_id="c1", content={"hits": []}),
    ...         ),
    ...     ),
    ... )
    >>> fd, p = tempfile.mkstemp(suffix=".jsonl"); os.close(fd)
    >>> save_jsonl(trace, p)
    >>> load_jsonl(p).steps[0].call.tool
    'search'
    >>> os.unlink(p)
    """
    p = Path(path)
    steps: list[TraceStep] = []
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise TraceParseError(f"Could not read {p}: {exc}") from exc

    for line_number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TraceParseError(f"{p}:{line_number}: invalid JSON: {exc.msg}") from exc
        except RecursionError as exc:
            # Deeply-nested JSON (crafted traces) can blow the interpreter
            # stack inside the stdlib JSON decoder. Surface it as a parse
            # error so callers with `except TraceParseError:` don't crash.
            raise TraceParseError(
                f"{p}:{line_number}: JSON nested too deep (RecursionError)"
            ) from exc
        if not isinstance(record, dict):
            raise TraceParseError(
                f"{p}:{line_number}: expected JSON object, got {type(record).__name__}"
            )
        steps.append(_record_to_step(record, path=p, line_number=line_number))

    return Trace(
        steps=tuple(steps),
        trace_id=trace_id,
        metadata=trace_metadata or {},
    )


def save_jsonl(trace: Trace, path: str | Path) -> None:
    """Serialize a :class:`~tooltrip.Trace` to a JSONL file.

    Writes atomically: content goes to ``<path>.tmp`` and is only renamed
    to ``path`` after the full trace serializes without error. On crash
    during write, the destination file is unchanged.

    Parameters
    ----------
    trace
        The trace to write.
    path
        Destination path. Parent directory must exist.
    """
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            for step in trace.steps:
                fh.write(json.dumps(_step_to_record(step), ensure_ascii=False))
                fh.write("\n")
        tmp.replace(p)
    except BaseException:
        # Roll back a partial tmp file on any error; success path already renamed it.
        tmp.unlink(missing_ok=True)
        raise


def _record_to_step(
    record: dict[str, Any],
    *,
    path: Path,
    line_number: int,
) -> TraceStep:
    """Build a :class:`TraceStep` from one deserialized JSONL line."""
    unknown = set(record.keys()) - _ALLOWED_FIELDS
    if unknown:
        raise TraceParseError(
            f"{path}:{line_number}: unknown field(s) {sorted(unknown)}. "
            f"Allowed: {sorted(_ALLOWED_FIELDS)}."
        )
    missing = _REQUIRED_FIELDS - set(record.keys())
    if missing:
        raise TraceParseError(f"{path}:{line_number}: missing required field(s) {sorted(missing)}.")

    call_id = record["call_id"]
    timestamp = _parse_timestamp(record.get("timestamp"), path=path, line_number=line_number)

    try:
        call = ToolCall(
            call_id=call_id,
            tool=record["tool"],
            arguments=record.get("arguments") or {},
            timestamp=timestamp,
            metadata=record.get("call_metadata") or {},
        )
        response = ToolResponse(
            call_id=call_id,
            content=record.get("response_content"),
            status=record.get("response_status"),
            is_error=bool(record.get("response_is_error", False)),
            timestamp=None,
            metadata=record.get("response_metadata") or {},
        )
    except ValidationError as exc:
        raise TraceParseError(f"{path}:{line_number}: failed to build TraceStep: {exc}") from exc
    agent_text = record.get("agent_text_after")
    if agent_text is not None and not isinstance(agent_text, str):
        raise TraceParseError(
            f"{path}:{line_number}: `agent_text_after` must be a string or null, "
            f"got {type(agent_text).__name__}."
        )
    return TraceStep(call=call, response=response, agent_text_after=agent_text)


def _step_to_record(step: TraceStep) -> dict[str, JsonValue]:
    """Flatten a :class:`TraceStep` to the canonical JSONL record shape."""
    record: dict[str, JsonValue] = {
        "call_id": step.call.call_id,
        "tool": step.call.tool,
        "arguments": dict(step.call.arguments),
        "response_content": step.response.content,
        "response_status": step.response.status,
        "response_is_error": step.response.is_error,
    }
    if step.call.timestamp is not None:
        record["timestamp"] = step.call.timestamp.isoformat()
    if step.call.metadata:
        record["call_metadata"] = dict(step.call.metadata)
    if step.response.metadata:
        record["response_metadata"] = dict(step.response.metadata)
    if step.agent_text_after is not None:
        record["agent_text_after"] = step.agent_text_after
    return record


def _parse_timestamp(
    raw: object,
    *,
    path: Path,
    line_number: int,
) -> datetime | None:
    """Accept ISO-8601 string timestamps; reject other types."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise TraceParseError(
            f"{path}:{line_number}: `timestamp` must be an ISO-8601 string, "
            f"got {type(raw).__name__}."
        )
    try:
        return datetime.fromisoformat(raw)
    except ValueError as exc:
        raise TraceParseError(
            f"{path}:{line_number}: unparseable timestamp {raw!r}: {exc}"
        ) from exc


__all__ = ["load_jsonl", "save_jsonl"]
