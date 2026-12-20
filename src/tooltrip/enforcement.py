"""Response replacement for ``enforce=True`` style post-hoc evaluation.

tooltrip's core :class:`~tooltrip.Harness` is a *pure* analyzer — it
reads a trace, emits verdicts, mutates nothing. But the headline design
goal is to also support the SilentGuard-style question *"did the agent
abstain correctly when the tool lied?"*. Answering that requires
rewriting the trace so the faulted response is replaced with a canonical
abstain token, after which the downstream agent text can be re-evaluated
(either by running the agent again on the rewritten trace, or by
checking what it *did* say against the known-faulted tool response).

This module provides the rewrite as a pure function. It does not run
the agent; it only produces the input a downstream re-run or re-check
would use.
"""

from __future__ import annotations

from typing import Final

from tooltrip.core import Report
from tooltrip.exceptions import ConfigError
from tooltrip.types import (
    JsonValue,
    ToolResponse,
    Trace,
    TraceStep,
    Verdict,
)

#: Content payload written to responses whose steps had ≥1 FAIL verdict.
#:
#: The shape is a dict with a sentinel key so downstream code can detect
#: the replacement without ambiguity (JSON scalars like ``"ABSTAIN"``
#: could collide with legitimate tool output).
ABSTAIN_SENTINEL_KEY: Final[str] = "tooltrip_enforced_abstain"

#: Default status attached to replaced responses.
ABSTAIN_STATUS: Final[str] = "tooltrip_abstain"


def replace_faulted_responses(
    trace: Trace,
    report: Report,
    *,
    extra_fields: dict[str, JsonValue] | None = None,
) -> Trace:
    """Return a new :class:`~tooltrip.Trace` with faulted responses replaced.

    For every step that produced ≥1 FAIL verdict in ``report``, the step's
    response is replaced with a canonical abstain-token response. The
    token carries:

    * ``content``: ``{"tooltrip_enforced_abstain": True, "failed_invariants":
      [names...], "reasons": [summaries...], ...}``
    * ``status``: ``"tooltrip_abstain"``
    * ``is_error``: ``True``
    * Original ``metadata`` is preserved.

    Call identities, arguments, timestamps, and ``agent_text_after`` are
    not touched. Steps with no FAIL verdicts pass through unchanged.

    Parameters
    ----------
    trace
        The source trace that was passed to :meth:`Harness.verify`.
    report
        The :class:`~tooltrip.Report` produced from that trace. Must
        have come from the same trace (``report.trace_id`` must match
        ``trace.trace_id`` when both are present).
    extra_fields
        Optional extra fields merged into the abstain-token content.
        Useful for threading a replay id, enforcement policy name, or
        deployment-specific metadata through to the rewritten response.

    Returns
    -------
    Trace
        A new trace with the same ``trace_id`` and ``metadata`` as the
        input. Steps are either unchanged or rewritten; the length and
        step order are preserved.

    Raises
    ------
    ConfigError
        If the report's ``trace_id`` disagrees with the trace's.

    Examples
    --------
    >>> from tooltrip import Harness, ToolCall, ToolResponse, Trace, TraceStep
    >>> from tooltrip.invariants import SchemaConformance
    >>> from tooltrip.enforcement import replace_faulted_responses
    >>> trace = Trace(steps=(
    ...     TraceStep(
    ...         call=ToolCall(call_id="c1", tool="search", arguments={}),
    ...         response=ToolResponse(call_id="c1", content={"hits": []}),
    ...     ),
    ... ))
    >>> inv = SchemaConformance(argument_schemas={
    ...     "search": {"type": "object", "required": ["query"]},
    ... })
    >>> report = Harness(invariants=[inv]).verify(trace)
    >>> enforced = replace_faulted_responses(trace, report)
    >>> enforced.steps[0].response.status
    'tooltrip_abstain'
    """
    if (
        trace.trace_id is not None
        and report.trace_id is not None
        and trace.trace_id != report.trace_id
    ):
        raise ConfigError(
            f"replace_faulted_responses: trace_id mismatch between trace "
            f"({trace.trace_id!r}) and report ({report.trace_id!r}). "
            f"The report must have come from this trace."
        )

    failures_by_call: dict[str, list[Verdict]] = {}
    for verdict in report.failures():
        failures_by_call.setdefault(verdict.call_id, []).append(verdict)

    # Always construct a fresh Trace — even on the all-pass path. Pydantic's
    # `frozen=True` blocks REASSIGNMENT of top-level fields but does not deep-
    # freeze the dict values: `step.response.metadata["enforced_at"] = x`
    # would mutate the original trace's response metadata through the returned
    # handle. Deep-copy every step via `model_copy(deep=True)` so nothing
    # downstream aliases the input.
    new_steps: list[TraceStep] = []
    for step in trace.steps:
        fails = failures_by_call.get(step.call.call_id)
        if not fails:
            new_steps.append(step.model_copy(deep=True))
            continue
        new_steps.append(_rewrite_step(step, fails, extra_fields))

    return Trace(
        steps=tuple(new_steps),
        trace_id=trace.trace_id,
        metadata=dict(trace.metadata),
    )


def _rewrite_step(
    step: TraceStep,
    fails: list[Verdict],
    extra_fields: dict[str, JsonValue] | None,
) -> TraceStep:
    """Build a replacement step whose response is the abstain token."""
    invariant_names: list[JsonValue] = []
    reasons: list[JsonValue] = []
    for v in fails:
        invariant_names.append(v.invariant)
        reasons.append(v.evidence.summary if v.evidence is not None else "")

    content: dict[str, JsonValue] = {
        ABSTAIN_SENTINEL_KEY: True,
        "failed_invariants": invariant_names,
        "reasons": reasons,
    }
    if extra_fields:
        content.update(extra_fields)

    new_response = ToolResponse(
        call_id=step.response.call_id,
        content=content,
        status=ABSTAIN_STATUS,
        is_error=True,
        timestamp=step.response.timestamp,
        # Deep-copy response metadata so a caller mutating the returned trace's
        # response metadata doesn't bleed into the input trace. The pydantic
        # `frozen=True` on `ToolResponse` blocks `.metadata = ...` reassignment
        # but not `.metadata["k"] = v`.
        metadata=dict(step.response.metadata),
    )
    # The call's top-level fields are immutable (strings/datetimes), but its
    # `arguments` and `metadata` dicts can be mutated through the returned
    # handle. Deep-copy via `model_copy(deep=True)`.
    return TraceStep(
        call=step.call.model_copy(deep=True),
        response=new_response,
        agent_text_after=step.agent_text_after,
    )


def is_abstain_response(response: ToolResponse) -> bool:
    """Return True iff ``response`` is a tooltrip-enforced abstain token.

    Downstream code can call this to detect that the harness has already
    rewritten this step, and route accordingly (log, re-raise, request
    fresh user input, etc.).
    """
    content = response.content
    if not isinstance(content, dict):
        return False
    return content.get(ABSTAIN_SENTINEL_KEY) is True


__all__ = [
    "ABSTAIN_SENTINEL_KEY",
    "ABSTAIN_STATUS",
    "is_abstain_response",
    "replace_faulted_responses",
]
