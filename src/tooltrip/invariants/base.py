"""Invariant ABC.

An invariant is a declarative, machine-checkable claim about the relationship
between a tool call and its response. Users and third parties subclass
:class:`Invariant` and implement a single method, :meth:`Invariant.check`,
which returns a :class:`~tooltrip.types.Verdict`.

Design notes
------------
The contract is intentionally one method. Everything else — a name, an
optional pass-through for unseen tools, a default abstain helper — is
provided by the base class. Subclass surface area is minimized so that
a user can write a working invariant in roughly ten lines.

Invariants must be *pure with respect to the trace*. They may read any
step via :class:`~tooltrip.types.CheckContext`, but they must never mutate
the trace or any of its members. Side effects on the outside world
(network, filesystem) are permitted only for invariants whose contract
explicitly requires them — typically :class:`IdempotencyReplay` — and
must be documented on the subclass.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from tooltrip.types import (
    CheckContext,
    Evidence,
    JsonValue,
    ToolCall,
    ToolResponse,
    Trace,
    Verdict,
    VerdictStatus,
)


class Invariant(ABC):
    """Base class for all invariants.

    Subclasses must implement :meth:`check`. The default :attr:`name` is the
    class name; override as a class attribute when a different reporting
    label is desired.

    Attributes
    ----------
    name
        Label used in verdicts and reports. Defaults to the class name,
        which is usually what you want.

    Examples
    --------
    >>> from tooltrip.invariants import Invariant
    >>> from tooltrip.types import (
    ...     CheckContext, ToolCall, ToolResponse, Verdict, VerdictStatus,
    ... )
    >>> class AlwaysPass(Invariant):
    ...     def check(self, call, response, ctx):
    ...         return self._pass(call)
    >>> inv = AlwaysPass()
    >>> inv.name
    'AlwaysPass'
    """

    name: str = ""

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Default ``name`` to the subclass's own class name."""
        super().__init_subclass__(**kwargs)
        if not cls.name:
            cls.name = cls.__name__

    def prepare(self, trace: Trace) -> None:  # noqa: B027
        """Build per-trace indices before the step loop; default is a no-op.

        Called by :meth:`Harness.verify` exactly once before the per-step
        loop. Stateful invariants whose per-step check would otherwise do
        an ``O(n)`` scan over prior steps should precompute whatever
        index they need here and store it as instance state — making
        :meth:`check` ``O(1)``.

        This hook is explicitly allowed to mutate ``self`` (but not
        ``trace``). It is the only method on :class:`Invariant` where
        mutating instance state is expected. The harness clears per-trace
        state after the loop by calling :meth:`reset`.

        Default behavior is a no-op, so stateless invariants need not
        override. B027 (empty method in ABC) is explicitly suppressed —
        this hook is optional by design.
        """

    def reset(self) -> None:  # noqa: B027
        """Clear any per-trace state set by :meth:`prepare`; default no-op.

        Called by :meth:`Harness.verify` after the per-step loop so that
        the same invariant instance can be reused for a later trace
        without stale state. B027 is suppressed deliberately — the hook
        is optional.
        """

    @abstractmethod
    def check(
        self,
        call: ToolCall,
        response: ToolResponse,
        ctx: CheckContext,
    ) -> Verdict:
        """Evaluate this invariant on a single call/response pair.

        Parameters
        ----------
        call
            The tool call being evaluated.
        response
            The response the tool returned.
        ctx
            Access to the surrounding trace and harness metadata.

        Returns
        -------
        Verdict
            One of PASS / FAIL / ABSTAIN. FAIL verdicts should carry
            evidence localizing the violation; ABSTAIN verdicts should
            explain why the invariant did not apply.
        """

    def _pass(self, call: ToolCall, summary: str | None = None) -> Verdict:
        """Build a PASS verdict for this invariant."""
        evidence = Evidence(summary=summary) if summary else None
        return Verdict(
            invariant=self.name,
            status=VerdictStatus.PASS,
            call_id=call.call_id,
            evidence=evidence,
        )

    def _fail(
        self,
        call: ToolCall,
        summary: str,
        fields: dict[str, JsonValue] | None = None,
    ) -> Verdict:
        """Build a FAIL verdict with localizing evidence."""
        evidence = Evidence(summary=summary, fields=fields or {})
        return Verdict(
            invariant=self.name,
            status=VerdictStatus.FAIL,
            call_id=call.call_id,
            evidence=evidence,
        )

    def _abstain(self, call: ToolCall, summary: str) -> Verdict:
        """Build an ABSTAIN verdict explaining why the check did not apply."""
        return Verdict(
            invariant=self.name,
            status=VerdictStatus.ABSTAIN,
            call_id=call.call_id,
            evidence=Evidence(summary=summary),
        )
