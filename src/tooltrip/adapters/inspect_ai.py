"""inspect-ai eval-log adapter.

Loads a :class:`~tooltrip.Trace` from the inspect-ai ``.eval``/``.json``
log format. tooltrip walks the sample's ``messages`` list and emits one
:class:`~tooltrip.TraceStep` per ``tool_calls`` entry on an ``assistant``
message, pairing it with the following ``tool`` message that carries
the tool's response.

Scope
-----
Supports inspect-ai log JSON as shipped by the public ``inspect`` CLI
(``inspect view --export``). The real format is versioned and may drift
— this adapter targets the shape documented at
<https://inspect.aisi.org.uk/eval-logs.html> and raises
:class:`~tooltrip.exceptions.TraceParseError` on anything unexpected so
drift surfaces as a loud failure, not a silent one.

The adapter reads JSON; if your log is in the binary ``.eval`` format,
convert with ``inspect view --export`` first, or load the JSON that
inspect writes alongside the binary.

v0.1 limitations
-----------------
- Assistant text between tool calls is captured as the
  ``agent_text_after`` of the *preceding* step. Leading text before the
  first tool call is discarded.
- Multi-sample logs are supported via :func:`load_inspect_log_samples`,
  which returns one :class:`~tooltrip.Trace` per sample.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tooltrip.exceptions import TraceParseError
from tooltrip.types import JsonValue, ToolCall, ToolResponse, Trace, TraceStep


def load_inspect_log(
    path: str | Path,
    *,
    sample_index: int = 0,
    trace_id: str | None = None,
) -> Trace:
    """Load a tooltrip Trace from an inspect-ai JSON eval log.

    Parameters
    ----------
    path
        Path to the inspect-ai JSON log file.
    sample_index
        Which sample in the log to convert. Default 0 (first sample).
    trace_id
        Optional id to attach. If ``None``, uses the sample's ``id``
        field if present.

    Returns
    -------
    Trace
        One step per tool call, in the message order from the log.

    Raises
    ------
    TraceParseError
        On unreadable files, invalid JSON, missing sample at
        ``sample_index``, or malformed message structure.

    Examples
    --------
    >>> # trace = load_inspect_log("logs/my-task.json")
    """
    p, samples = _read_samples(path)
    if sample_index < 0 or sample_index >= len(samples):
        raise TraceParseError(
            f"{p}: sample_index={sample_index} out of range (have {len(samples)})."
        )
    return _sample_to_trace(samples[sample_index], path=p, trace_id=trace_id)


def load_inspect_log_samples(path: str | Path) -> list[Trace]:
    """Load *every* sample in an inspect-ai JSON log as a parallel list of Traces.

    Use this for multi-sample eval runs (a whole task over many problems).
    Each returned trace inherits its sample's ``id`` field as ``trace_id``
    (stringified if non-string).

    Parameters
    ----------
    path
        Path to the inspect-ai JSON log file.

    Returns
    -------
    list[Trace]
        One Trace per sample, in file order.

    Raises
    ------
    TraceParseError
        On unreadable files, invalid JSON, or malformed sample structure.
    """
    p, samples = _read_samples(path)
    return [_sample_to_trace(s, path=p, trace_id=None) for s in samples]


def _read_samples(path: str | Path) -> tuple[Path, list[Any]]:
    """Open and parse the log file; return (path, samples_list)."""
    p = Path(path)
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise TraceParseError(f"Could not read {p}: {exc}") from exc
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TraceParseError(f"{p}: invalid JSON: {exc.msg}") from exc
    if not isinstance(doc, dict):
        raise TraceParseError(f"{p}: top-level must be an object.")
    samples = doc.get("samples")
    if not isinstance(samples, list) or not samples:
        raise TraceParseError(f"{p}: no `samples` array found.")
    return p, samples


def _sample_to_trace(
    sample: Any,
    *,
    path: Path,
    trace_id: str | None,
) -> Trace:
    """Convert one inspect-ai sample object into a Trace."""
    if not isinstance(sample, dict):
        raise TraceParseError(f"{path}: sample must be an object.")
    messages = sample.get("messages")
    if not isinstance(messages, list):
        raise TraceParseError(f"{path}: sample missing `messages` list.")
    steps = _messages_to_steps(messages, path=path)
    resolved = trace_id
    if resolved is None:
        sample_id = sample.get("id")
        if isinstance(sample_id, str):
            resolved = sample_id
        elif isinstance(sample_id, (int, float)):
            resolved = str(sample_id)
    return Trace(steps=tuple(steps), trace_id=resolved)


def _messages_to_steps(messages: list[Any], *, path: Path) -> list[TraceStep]:
    """Pair ``tool_calls`` on assistant messages with following ``tool`` responses.

    Algorithm:
      1. Scan messages left-to-right.
      2. On an ``assistant`` message with ``tool_calls``, record each call.
      3. When a ``tool`` message with ``tool_call_id=X`` arrives, pair it
         with the pending call X (first match wins).
      4. On the *next* ``assistant`` message, treat its ``content`` as the
         ``agent_text_after`` of the *last* emitted step.
    """
    pending: dict[str, ToolCall] = {}
    emitted: list[TraceStep] = []

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise TraceParseError(f"{path}: message {idx} is not an object.")
        role = msg.get("role")
        if role == "assistant":
            # If there's a still-unattached assistant text from earlier, it
            # becomes the agent_text_after of the previous emitted step.
            text = _extract_text(msg.get("content"))
            if text and emitted:
                emitted[-1] = _attach_text(emitted[-1], text)
            for tc in msg.get("tool_calls") or []:
                call = _parse_tool_call(tc, path=path)
                pending[call.call_id] = call
            continue
        if role == "tool":
            call_id = msg.get("tool_call_id")
            if not isinstance(call_id, str):
                raise TraceParseError(f"{path}: tool message {idx} missing string `tool_call_id`.")
            if call_id not in pending:
                raise TraceParseError(
                    f"{path}: tool message {idx} refers to unknown tool_call_id={call_id!r}."
                )
            call = pending.pop(call_id)
            response = _parse_tool_response(call_id, msg)
            emitted.append(TraceStep(call=call, response=response))
            continue
        # user / system / other roles are ignored for tool-trace extraction

    if pending:
        unresolved = sorted(pending.keys())
        raise TraceParseError(
            f"{path}: {len(unresolved)} tool call(s) with no matching response: {unresolved}"
        )
    return emitted


def _parse_tool_call(tc: Any, *, path: Path) -> ToolCall:
    if not isinstance(tc, dict):
        raise TraceParseError(f"{path}: tool_call entry is not an object: {tc!r}")
    call_id = tc.get("id")
    if not isinstance(call_id, str) or not call_id:
        raise TraceParseError(f"{path}: tool_call missing string `id`.")
    function = tc.get("function")
    if not isinstance(function, dict):
        raise TraceParseError(f"{path}: tool_call {call_id!r} missing `function` object.")
    name = function.get("name")
    if not isinstance(name, str):
        raise TraceParseError(f"{path}: tool_call {call_id!r} missing string `function.name`.")
    arguments_raw = function.get("arguments", {})
    arguments = _decode_arguments(arguments_raw, call_id=call_id, path=path)
    return ToolCall(call_id=call_id, tool=name, arguments=arguments)


def _parse_tool_response(call_id: str, msg: dict[str, Any]) -> ToolResponse:
    content_raw = msg.get("content")
    content: JsonValue = _normalize_tool_content(content_raw)
    status_raw = msg.get("status")
    status = status_raw if isinstance(status_raw, str) else None
    is_error = bool(msg.get("error") or msg.get("is_error", False))
    return ToolResponse(
        call_id=call_id,
        content=content,
        status=status,
        is_error=is_error,
    )


def _decode_arguments(raw: Any, *, call_id: str, path: Path) -> dict[str, JsonValue]:
    """Arguments may be a JSON string (OpenAI shape) or a dict (inspect shape)."""
    if isinstance(raw, dict):
        return _as_json_dict(raw)
    if isinstance(raw, str):
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TraceParseError(
                f"{path}: tool_call {call_id!r} has unparseable arguments string: {exc.msg}"
            ) from exc
        if not isinstance(decoded, dict):
            raise TraceParseError(
                f"{path}: tool_call {call_id!r} arguments decoded to "
                f"{type(decoded).__name__}, expected object."
            )
        return _as_json_dict(decoded)
    raise TraceParseError(
        f"{path}: tool_call {call_id!r} has invalid `arguments` of type {type(raw).__name__}."
    )


def _as_json_dict(d: dict[Any, Any]) -> dict[str, JsonValue]:
    out: dict[str, JsonValue] = {}
    for k, v in d.items():
        out[str(k)] = v
    return out


def _normalize_tool_content(raw: Any) -> JsonValue:
    """inspect-ai tool content is either a string, a dict, or a list of parts."""
    if raw is None or isinstance(raw, (str, bool, int, float)):
        return raw
    if isinstance(raw, dict):
        return {str(k): _normalize_tool_content(v) for k, v in raw.items()}
    if isinstance(raw, list):
        return [_normalize_tool_content(item) for item in raw]
    return str(raw)


def _extract_text(content: Any) -> str:
    """Pull plain text from an assistant message's ``content``.

    inspect-ai content can be either a string or a list of typed parts
    (``{"type": "text", "text": "..."}``). Non-text parts are skipped.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str):
                    pieces.append(text)
            elif isinstance(part, str):
                pieces.append(part)
        return "\n".join(pieces)
    return ""


def _attach_text(step: TraceStep, text: str) -> TraceStep:
    """Return a copy of ``step`` with ``agent_text_after`` set."""
    return TraceStep(call=step.call, response=step.response, agent_text_after=text)


__all__ = ["load_inspect_log", "load_inspect_log_samples"]
