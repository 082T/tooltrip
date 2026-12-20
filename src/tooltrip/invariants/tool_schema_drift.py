"""ToolSchemaDrift invariant.

Detects the "tool update gap" described in arxiv 2611.01976: a tool
whose signature changes between the time the agent was briefed and the
time it actually invokes the tool. The agent operates on the stale
signature; arguments arrive malformed or carrying attacker-controlled
extra keys.

tooltrip can't observe the agent's internal "briefed" signature, but it
can observe the *distribution of argument shapes* within a single trace.
When the same tool is called N times across the trace with
significantly different argument shapes — new keys appearing or
disappearing between calls — that's a schema-drift signature worth
flagging.

Scope
-----
This is a trace-level consistency check, not an external-schema check.
For external-schema validation use :class:`SchemaConformance`. The two
compose cleanly: declare the schema up front (SchemaConformance catches
*wrong* shapes) and let ToolSchemaDrift catch *shifting* shapes within
the same run.
"""

from __future__ import annotations

from collections.abc import Iterable

from tooltrip.exceptions import ConfigError
from tooltrip.invariants.base import Invariant
from tooltrip.types import CheckContext, JsonValue, ToolCall, ToolResponse, Trace, Verdict


class ToolSchemaDrift(Invariant):
    """Fail when a tool's argument-key set changes within the trace.

    Parameters
    ----------
    tools
        Optional set of tool names to check. If ``None`` (default),
        every tool in the trace is checked. Use this to narrow the
        invariant to tools whose argument signature is expected to be
        stable.
    anchor
        Which call anchors the "canonical" key set: ``"first"`` (the
        first observation) or ``"largest"`` (the call with the largest
        argument-key set seen so far). Default ``"first"`` — matches
        the first-anchor semantics used by :class:`IdempotencyReplay`.

    Raises
    ------
    ConfigError
        If ``anchor`` is not one of ``"first"`` or ``"largest"``.

    Notes
    -----
    The first occurrence of a tool ABSTAINS (no prior to compare).
    Subsequent calls PASS iff their argument-key set is exactly equal
    to the anchor's; otherwise FAIL with a diff.

    This invariant doesn't inspect argument *values*, only keys. Value-
    level drift is out of scope — use :class:`SchemaConformance` or a
    custom invariant for that.

    Examples
    --------
    >>> inv = ToolSchemaDrift()
    >>> inv.name
    'ToolSchemaDrift'
    """

    def __init__(
        self,
        *,
        tools: Iterable[str] | None = None,
        anchor: str = "first",
    ) -> None:
        if anchor not in ("first", "largest"):
            raise ConfigError(
                f"ToolSchemaDrift: `anchor` must be 'first' or 'largest', got {anchor!r}."
            )
        self._tools = frozenset(tools) if tools is not None else None
        self._anchor = anchor
        # Per-trace index: step_index → (anchor_keys, anchor_call_id). None when
        # the current step is itself the earliest observation of its tool.
        # Keyed on step_index because call_id is user-supplied and not required
        # to be unique within a trace; step indices are unique by construction.
        self._anchor_by_step_index: dict[int, tuple[frozenset[str], str] | None] = {}

    def prepare(self, trace: Trace) -> None:
        """Build a step_index → anchor index in one O(n) pass.

        For ``anchor='first'`` the anchor for every subsequent call is the
        earliest observation's key set. For ``anchor='largest'`` the anchor
        for each call is the (prior) largest key set seen for that tool up
        to but not including the current step — matching the original
        semantic exactly.
        """
        self._anchor_by_step_index.clear()
        first_seen: dict[str, tuple[frozenset[str], str]] = {}
        largest_seen: dict[str, tuple[frozenset[str], str]] = {}
        for i, step in enumerate(trace.steps):
            tool = step.call.tool
            keys = frozenset(step.call.arguments.keys())
            anchor = first_seen.get(tool) if self._anchor == "first" else largest_seen.get(tool)
            self._anchor_by_step_index[i] = anchor
            if tool not in first_seen:
                first_seen[tool] = (keys, step.call.call_id)
            best = largest_seen.get(tool)
            if best is None or len(keys) > len(best[0]):
                largest_seen[tool] = (keys, step.call.call_id)

    def reset(self) -> None:
        """Clear the per-trace index."""
        self._anchor_by_step_index.clear()

    def check(
        self,
        call: ToolCall,
        response: ToolResponse,
        ctx: CheckContext,
    ) -> Verdict:
        """Compare this call's argument keys to the anchor for its tool."""
        if self._tools is not None and call.tool not in self._tools:
            return self._abstain(call, summary=f"tool {call.tool!r} not in the checked set")

        current_keys = set(call.arguments.keys())
        if ctx.step_index in self._anchor_by_step_index:
            precomputed = self._anchor_by_step_index[ctx.step_index]
            if precomputed is None:
                anchor_keys: set[str] | None = None
                anchor_call_id: str | None = None
            else:
                anchor_keys = set(precomputed[0])
                anchor_call_id = precomputed[1]
        else:
            anchor_keys, anchor_call_id = self._find_anchor(call.tool, ctx)
        if anchor_keys is None:
            return self._abstain(
                call,
                summary=f"first observation of tool {call.tool!r} in this trace",
            )

        if current_keys == anchor_keys:
            return self._pass(call)

        added = sorted(current_keys - anchor_keys)
        removed = sorted(anchor_keys - current_keys)
        added_js: list[JsonValue] = []
        added_js.extend(added)
        removed_js: list[JsonValue] = []
        removed_js.extend(removed)
        anchor_js: list[JsonValue] = []
        anchor_js.extend(sorted(anchor_keys))
        return self._fail(
            call,
            summary=(
                f"argument schema drift on tool {call.tool!r} vs anchor "
                f"call_id={anchor_call_id!r}: +{added} -{removed}"
            ),
            fields={
                "tool": call.tool,
                "anchor_call_id": anchor_call_id,
                "anchor_keys": anchor_js,
                "added": added_js,
                "removed": removed_js,
            },
        )

    def _find_anchor(
        self,
        tool: str,
        ctx: CheckContext,
    ) -> tuple[set[str] | None, str | None]:
        """Return (anchor_keys, anchor_call_id) for the current tool."""
        best_keys: set[str] | None = None
        best_call_id: str | None = None
        for i in range(ctx.step_index):
            prior = ctx.trace.steps[i]
            if prior.call.tool != tool:
                continue
            keys = set(prior.call.arguments.keys())
            if self._anchor == "first":
                return keys, prior.call.call_id
            # largest
            if best_keys is None or len(keys) > len(best_keys):
                best_keys = keys
                best_call_id = prior.call.call_id
        return best_keys, best_call_id


__all__ = ["ToolSchemaDrift"]
