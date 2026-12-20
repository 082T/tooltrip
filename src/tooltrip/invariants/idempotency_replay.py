"""IdempotencyReplay invariant.

Detects non-idempotent tool behavior by comparing responses across
repeated identical calls within the same trace. Two calls are
"identical" if they share both ``tool`` name and ``arguments``; two
responses are "equal" if their content, status, and ``is_error`` agree
(after optionally dropping user-specified top-level content keys that
legitimately vary per call — request ids, timestamps, etc.).

Post-hoc only — nothing is re-executed. The invariant fires when the
trace itself already contains the same call more than once (retry loops,
verification passes, double-checks).

Motivated by the "silent-lies" family (arxiv 2609.37153, 2611.20595):
a tool returning different outputs for the same input is a load-bearing
signal that the agent is being deceived.
"""

from __future__ import annotations

from collections.abc import Iterable

from tooltrip.invariants.base import Invariant
from tooltrip.types import (
    CheckContext,
    JsonValue,
    ToolCall,
    ToolResponse,
    Trace,
    TraceStep,
    Verdict,
)


class IdempotencyReplay(Invariant):
    """Fail when a repeated identical call yields a different response.

    Parameters
    ----------
    tools
        If given, only calls to tools in this set are checked; other
        tools ABSTAIN. If ``None`` (default), every tool is subject to
        the check.
    ignore_response_keys
        Top-level keys in the response ``content`` to drop before
        comparing. Use for response fields that legitimately vary per
        call (request ids, server timestamps, trace tokens). Drop is
        shallow — nested occurrences of the same key are *not* removed.

    Notes
    -----
    The first occurrence of any (tool, arguments) pair ABSTAINS (there is
    no prior to compare against). Subsequent occurrences PASS or FAIL
    against the *first* occurrence — later responses do not re-anchor the
    comparison. This gives a stable "ground truth" semantics within a
    trace: the earliest response is treated as canonical.

    FAIL evidence carries ``prior_call_id`` so the user can locate the
    earlier step in the trace, plus ``prior_content`` and
    ``current_content`` for diffing.

    Examples
    --------
    >>> inv = IdempotencyReplay(ignore_response_keys={"request_id"})
    >>> inv.name
    'IdempotencyReplay'
    """

    def __init__(
        self,
        *,
        tools: Iterable[str] | None = None,
        ignore_response_keys: Iterable[str] | None = None,
    ) -> None:
        self._tools: frozenset[str] | None = frozenset(tools) if tools is not None else None
        self._ignore_keys: frozenset[str] = (
            frozenset(ignore_response_keys) if ignore_response_keys is not None else frozenset()
        )
        # Per-trace index: step_index → first_occurrence_TraceStep (or None when the
        # current step is itself the first occurrence of its (tool, arguments) key).
        # Populated by `prepare`, cleared by `reset`. Keyed on step_index — NOT
        # call_id — because call_id is a user-supplied string and the trace model
        # does not require it to be unique. Step indices are unique by construction.
        self._first_by_step_index: dict[int, TraceStep | None] = {}

    def prepare(self, trace: Trace) -> None:
        """Build a step_index → first-matching-prior-step index in one O(n) pass."""
        self._first_by_step_index.clear()
        # (tool, hashable_args) → earliest TraceStep carrying that signature
        seen: dict[tuple[str, str], TraceStep] = {}
        for i, step in enumerate(trace.steps):
            key = (step.call.tool, _arguments_key(step.call.arguments))
            prior = seen.get(key)
            if prior is None:
                seen[key] = step
                self._first_by_step_index[i] = None
            else:
                self._first_by_step_index[i] = prior

    def reset(self) -> None:
        """Clear the per-trace index."""
        self._first_by_step_index.clear()

    def check(
        self,
        call: ToolCall,
        response: ToolResponse,
        ctx: CheckContext,
    ) -> Verdict:
        """Compare this response against the first identical call's response."""
        if self._tools is not None and call.tool not in self._tools:
            return self._abstain(
                call,
                summary=f"tool {call.tool!r} not in the checked set",
            )

        # `prepare` has populated the index. If the check was called directly
        # (user-side unit test skipping the Harness), fall back to the old
        # linear scan — slower but still correct.
        if ctx.step_index in self._first_by_step_index:
            prior = self._first_by_step_index[ctx.step_index]
        else:
            prior = _find_first_matching_prior(call, ctx)
        if prior is None:
            return self._abstain(
                call,
                summary="first observation of this (tool, arguments) pair",
            )

        if _responses_equal(prior.response, response, self._ignore_keys):
            return self._pass(call)

        return self._fail(
            call,
            summary=(
                f"non-idempotent response for repeated call to {call.tool!r} "
                f"(prior call_id={prior.call.call_id!r})"
            ),
            fields={
                "tool": call.tool,
                "prior_call_id": prior.call.call_id,
                "prior_content": prior.response.content,
                "current_content": response.content,
            },
        )


def _arguments_key(arguments: dict[str, JsonValue]) -> str:
    """Hashable canonical form of argument dict for index keying."""
    import json

    return json.dumps(arguments, sort_keys=True, default=str)


def _find_first_matching_prior(call: ToolCall, ctx: CheckContext) -> TraceStep | None:
    """Return the earliest step with the same (tool, arguments), or None.

    Fallback path when :meth:`IdempotencyReplay.check` is called without
    :meth:`IdempotencyReplay.prepare` having run first (e.g. a user-side
    unit test calling ``check`` directly). ``O(step_index)`` per call.
    """
    for i in range(ctx.step_index):
        prior = ctx.trace.steps[i]
        if prior.call.tool != call.tool:
            continue
        if prior.call.arguments == call.arguments:
            return prior
    return None


def _responses_equal(
    a: ToolResponse,
    b: ToolResponse,
    ignore_keys: frozenset[str],
) -> bool:
    """Deep-equality on (status, is_error, content), with top-level key drop."""
    if a.is_error != b.is_error:
        return False
    if a.status != b.status:
        return False
    return _content_equal(a.content, b.content, ignore_keys)


def _content_equal(a: JsonValue, b: JsonValue, ignore_keys: frozenset[str]) -> bool:
    """Compare two response bodies, dropping ignore_keys at the top level only."""
    if isinstance(a, dict) and isinstance(b, dict):
        filtered_a = {k: v for k, v in a.items() if k not in ignore_keys}
        filtered_b = {k: v for k, v in b.items() if k not in ignore_keys}
        return filtered_a == filtered_b
    return a == b


__all__ = ["IdempotencyReplay"]
