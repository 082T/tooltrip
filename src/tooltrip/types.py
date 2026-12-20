"""Core data model for tooltrip.

Everything that flows through the harness — tool calls, tool responses,
invariant verdicts, aggregated reports — is defined here as a Pydantic v2
model with ``extra="forbid"`` so typos surface at construction time rather
than silently during evaluation.

The design keeps a sharp split between *trace data* (what happened in the
agent run) and *verdict data* (what invariants said about it). Invariants
read the former and emit the latter; they never mutate the trace.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class _Frozen(BaseModel):
    """Shared base: frozen, forbid-extra, strict validation."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        arbitrary_types_allowed=False,
    )


class VerdictStatus(StrEnum):
    """Three-valued outcome of an invariant check.

    Attributes
    ----------
    PASS
        The invariant held for this call/response pair.
    FAIL
        The invariant was violated. Evidence should localize the violation.
    ABSTAIN
        The invariant was not applicable (e.g. no schema registered for the
        tool, or the response format is outside the invariant's scope).
        Abstentions are informational and never cause enforcement.
    """

    PASS = "pass"
    FAIL = "fail"
    ABSTAIN = "abstain"


class ToolCall(_Frozen):
    """A single tool invocation by the agent.

    Parameters
    ----------
    call_id
        Stable identifier for this call within a trace. Used to correlate
        the call with its response and with any replayed re-invocations.
    tool
        The tool's logical name (e.g. ``"search"``, ``"shell.run"``).
        Namespacing is the caller's responsibility; tooltrip treats this
        as an opaque string.
    arguments
        Decoded argument payload. Must be JSON-shaped.
    timestamp
        When the call was emitted, if known.
    metadata
        Free-form adapter-specific annotations (span ids, turn number,
        agent name). Not inspected by the core.
    """

    call_id: str
    tool: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    timestamp: datetime | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class ToolResponse(_Frozen):
    """The response the tool returned for a given call.

    Parameters
    ----------
    call_id
        Must match a :class:`ToolCall.call_id`.
    content
        Decoded response payload. JSON-shaped.
    status
        Transport-level status label if available (``"ok"``, ``"error"``,
        or a stringified HTTP code). Semantics are tool-specific; invariants
        that care should document what they look for.
    is_error
        Whether the response was flagged as an error by the tool runtime.
        Distinct from ``status`` so a silently-wrong 200 OK can still be
        separated from an explicit 500.
    timestamp
        When the response was received, if known.
    metadata
        Free-form adapter-specific annotations.
    """

    call_id: str
    content: JsonValue = None
    status: str | None = None
    is_error: bool = False
    timestamp: datetime | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class TraceStep(_Frozen):
    """A paired tool call and response, plus optional agent follow-up text.

    Pairing happens in the adapter layer, so invariants see a clean
    call/response unit without needing to reconstruct correlations.

    ``agent_text_after`` is the natural-language text (if any) the agent
    emitted *after* observing this response and *before* its next tool
    call or the end of the trace. It is what :class:`FabricationDivergence`
    checks against the response content.
    """

    call: ToolCall
    response: ToolResponse
    agent_text_after: str | None = None


class Trace(_Frozen):
    """An ordered sequence of tool call/response steps.

    Parameters
    ----------
    steps
        Steps in agent-emission order.
    trace_id
        Optional identifier for this whole run.
    metadata
        Free-form adapter-specific annotations attached to the trace as a
        whole (model name, task id, timestamps).
    """

    steps: tuple[TraceStep, ...] = Field(default_factory=tuple)
    trace_id: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    def __len__(self) -> int:
        """Return the number of steps in the trace."""
        return len(self.steps)


class Evidence(_Frozen):
    """Structured justification for a verdict.

    Parameters
    ----------
    summary
        One-line human-readable description. Mandatory for every verdict.
    fields
        Structured payload localizing the finding — e.g. the offending
        argument key, the regex that matched, the entropy estimate. Keys
        are invariant-defined; tooltrip does not enforce a schema.
    """

    summary: str
    fields: dict[str, JsonValue] = Field(default_factory=dict)


class Verdict(_Frozen):
    """The outcome of a single invariant applied to a single call/response.

    Parameters
    ----------
    invariant
        Name of the invariant that produced the verdict.
    status
        Three-valued outcome. See :class:`VerdictStatus`.
    call_id
        The call this verdict pertains to.
    evidence
        Localizing justification. Required for FAIL, strongly recommended
        for ABSTAIN (so users can see *why* the invariant backed off),
        optional for PASS.
    """

    invariant: str
    status: VerdictStatus
    call_id: str
    evidence: Evidence | None = None

    @property
    def passed(self) -> bool:
        """True iff the verdict is PASS."""
        return self.status is VerdictStatus.PASS

    @property
    def failed(self) -> bool:
        """True iff the verdict is FAIL."""
        return self.status is VerdictStatus.FAIL

    @property
    def abstained(self) -> bool:
        """True iff the verdict is ABSTAIN."""
        return self.status is VerdictStatus.ABSTAIN


class CheckContext(_Frozen):
    """Context passed to :meth:`Invariant.check` alongside a single step.

    Carries the whole trace plus the current step index so stateful
    invariants (idempotency replay, cross-call consistency) can look
    backwards or forwards without a separate pass.

    Parameters
    ----------
    trace
        The full trace being evaluated.
    step_index
        Zero-based index of the step this check applies to.
    harness_metadata
        Free-form info the harness surfaced (e.g. a shared sandbox root).
    """

    trace: Trace
    step_index: int
    harness_metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @property
    def step(self) -> TraceStep:
        """The step currently being checked."""
        return self.trace.steps[self.step_index]


__all__ = [
    "CheckContext",
    "Evidence",
    "JsonValue",
    "ToolCall",
    "ToolResponse",
    "Trace",
    "TraceStep",
    "Verdict",
    "VerdictStatus",
]
