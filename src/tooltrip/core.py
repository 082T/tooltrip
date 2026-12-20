"""Harness and Report.

The harness iterates a :class:`~tooltrip.types.Trace`, applies every
registered invariant to every step, and collects the resulting verdicts
into a :class:`Report`. Nothing is replayed, nothing is mutated — this is
the post-hoc analyzer path from the design doc.

Enforcement (abstain-replacement of faulted responses on replay) is a
separate concern that will land in a follow-up module; this core keeps
``verify`` pure.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Literal

from tooltrip.exceptions import ConfigError, InvariantError
from tooltrip.types import (
    CheckContext,
    Evidence,
    JsonValue,
    Trace,
    Verdict,
    VerdictStatus,
)

if TYPE_CHECKING:
    from tooltrip.invariants.base import Invariant

_LOG = logging.getLogger("tooltrip")

VerdictObserver = Callable[[Verdict], None]
OnError = Literal["raise", "abstain", "skip"]


class Report:
    """Collected verdicts from a single harness run.

    Reports are immutable snapshots. Construct them via :meth:`Harness.verify`;
    do not instantiate directly.

    Parameters
    ----------
    verdicts
        All verdicts produced during the run, in emission order (step-major,
        invariant-order-preserving within each step). When the harness was
        built with ``store_passes=False`` PASS verdicts are omitted here —
        aggregate counts still include them via ``total_counts``.
    trace_id
        The ``trace_id`` of the trace that produced these verdicts, if any.
    total_counts
        Aggregate counts covering *all* verdicts (including omitted
        passes). When ``None`` (direct-construction path, mainly tests)
        counts are derived from ``verdicts``.
    """

    __slots__ = ("_total_counts", "_trace_id", "_verdicts")

    def __init__(
        self,
        verdicts: Sequence[Verdict],
        trace_id: str | None,
        *,
        total_counts: dict[VerdictStatus, int] | None = None,
    ) -> None:
        self._verdicts: tuple[Verdict, ...] = tuple(verdicts)
        self._trace_id = trace_id
        if total_counts is not None:
            self._total_counts: dict[VerdictStatus, int] = {
                status: total_counts.get(status, 0) for status in VerdictStatus
            }
        else:
            counter: Counter[VerdictStatus] = Counter(v.status for v in self._verdicts)
            self._total_counts = {status: counter.get(status, 0) for status in VerdictStatus}

    @property
    def verdicts(self) -> tuple[Verdict, ...]:
        """All retained verdicts in emission order (may exclude passes)."""
        return self._verdicts

    @property
    def trace_id(self) -> str | None:
        """ID of the originating trace, if the trace carried one."""
        return self._trace_id

    def failures(self) -> tuple[Verdict, ...]:
        """Return only FAIL verdicts."""
        return tuple(v for v in self._verdicts if v.failed)

    def abstentions(self) -> tuple[Verdict, ...]:
        """Return only ABSTAIN verdicts."""
        return tuple(v for v in self._verdicts if v.abstained)

    def passes(self) -> tuple[Verdict, ...]:
        """Return only PASS verdicts (empty when ``store_passes=False``)."""
        return tuple(v for v in self._verdicts if v.passed)

    def counts(self) -> dict[VerdictStatus, int]:
        """Aggregate verdicts by status (covers omitted passes too)."""
        return dict(self._total_counts)

    def failures_by_invariant(self) -> dict[str, int]:
        """Count fails per invariant name."""
        counter: Counter[str] = Counter(v.invariant for v in self._verdicts if v.failed)
        return dict(counter)

    def summary(self) -> str:
        """One-line human-readable summary suitable for logs."""
        counts = self.counts()
        total = sum(counts.values())
        fails = counts[VerdictStatus.FAIL]
        abstains = counts[VerdictStatus.ABSTAIN]
        detail = ""
        if fails:
            per_inv = ", ".join(f"{name}x{n}" for name, n in self.failures_by_invariant().items())
            detail = f" ({per_inv})"
        return (
            f"{total} verdicts | {fails} fail{detail} | "
            f"{abstains} abstain | {counts[VerdictStatus.PASS]} pass"
        )

    def __len__(self) -> int:
        """Return the total number of verdicts in this report."""
        return len(self._verdicts)

    def __iter__(self) -> Iterator[Verdict]:
        """Iterate verdicts in emission order."""
        return iter(self._verdicts)


class Harness:
    """Runs a stack of invariants over a trace.

    Parameters
    ----------
    invariants
        Invariants to apply, in evaluation order. Must be non-empty.
        Duplicate :attr:`Invariant.name` values are rejected so reports
        remain unambiguous.
    harness_metadata
        Values surfaced to every :class:`~tooltrip.types.CheckContext`.
        Use this for cross-invariant shared state (e.g. a sandbox root).

    Raises
    ------
    ConfigError
        If ``invariants`` is empty or contains name collisions.

    Examples
    --------
    >>> from tooltrip import Harness
    >>> from tooltrip.invariants import Invariant
    >>> from tooltrip.types import ToolCall, ToolResponse, Trace, TraceStep
    >>> class HasCallId(Invariant):
    ...     def check(self, call, response, ctx):
    ...         if call.call_id:
    ...             return self._pass(call)
    ...         return self._fail(call, "missing call_id")
    >>> trace = Trace(steps=(TraceStep(
    ...     call=ToolCall(call_id="c1", tool="search"),
    ...     response=ToolResponse(call_id="c1"),
    ... ),))
    >>> report = Harness(invariants=[HasCallId()]).verify(trace)
    >>> len(report)
    1
    """

    def __init__(
        self,
        invariants: Sequence[Invariant],
        *,
        harness_metadata: dict[str, JsonValue] | None = None,
        store_passes: bool = True,
        on_error: OnError = "raise",
        observer: VerdictObserver | None = None,
    ) -> None:
        if not invariants:
            raise ConfigError(
                "Harness requires at least one invariant. Pass invariants=[<Invariant()>, ...]."
            )
        if on_error not in ("raise", "abstain", "skip"):
            raise ConfigError(
                f"Harness: on_error must be 'raise', 'abstain', or 'skip'; got {on_error!r}."
            )
        seen: set[str] = set()
        for inv in invariants:
            if inv.name in seen:
                raise ConfigError(
                    f"Duplicate invariant name {inv.name!r}. Override "
                    f"`name` on one of the subclasses to disambiguate."
                )
            seen.add(inv.name)
        self._invariants: tuple[Invariant, ...] = tuple(invariants)
        self._harness_metadata: dict[str, JsonValue] = dict(harness_metadata or {})
        self._store_passes = store_passes
        self._on_error: OnError = on_error
        self._observer = observer

    @property
    def invariants(self) -> tuple[Invariant, ...]:
        """The invariant stack, in evaluation order."""
        return self._invariants

    def verify(self, trace: Trace) -> Report:
        """Apply every invariant to every step of ``trace``.

        Parameters
        ----------
        trace
            The trace to evaluate.

        Returns
        -------
        Report
            All verdicts, in step-major order. When ``store_passes=False``
            was passed to the constructor, PASS verdicts are omitted from
            the report but counted in :meth:`Report.counts`.

        Raises
        ------
        InvariantError
            If an invariant raises during :meth:`Invariant.check` and
            ``on_error='raise'`` (the default). Under ``on_error='abstain'``
            the exception becomes a synthetic ABSTAIN verdict; under
            ``on_error='skip'`` the step/invariant pair is silently dropped.
        """
        retained: list[Verdict] = []
        counts: Counter[VerdictStatus] = Counter()
        for verdict in self._iter_verdicts(trace):
            counts[verdict.status] += 1
            if self._observer is not None:
                self._observer(verdict)
            if self._store_passes or not verdict.passed:
                retained.append(verdict)
        return Report(
            verdicts=retained,
            trace_id=trace.trace_id,
            total_counts=dict(counts),
        )

    def verify_iter(self, trace: Trace) -> Iterator[Verdict]:
        """Stream verdicts step-major without materializing a Report.

        For long-horizon traces (thousands of steps) you can tail this
        iterator to an on-disk JSONL writer and bound in-memory state to
        a single verdict at a time. Honors the same ``on_error`` /
        ``observer`` contract as :meth:`verify`; does not honor
        ``store_passes`` (the caller controls retention).
        """
        yield from self._iter_verdicts(trace)

    def _iter_verdicts(self, trace: Trace) -> Iterator[Verdict]:
        try:
            # prepare() loop lives INSIDE the try so that if invariant N's
            # prepare raises, the already-prepared invariants 0..N-1 still
            # get their reset() called in the finally block below. Otherwise
            # a third-party stateful invariant would leak per-trace state.
            for inv in self._invariants:
                try:
                    inv.prepare(trace)
                except Exception as exc:
                    _LOG.exception("invariant %r prepare() raised", inv.name)
                    raise InvariantError(
                        f"Invariant {inv.name!r} raised during prepare(): {exc}"
                    ) from exc
            for step_index, step in enumerate(trace.steps):
                ctx = CheckContext(
                    trace=trace,
                    step_index=step_index,
                    harness_metadata=self._harness_metadata,
                )
                for inv in self._invariants:
                    try:
                        verdict = inv.check(step.call, step.response, ctx)
                    except Exception as exc:
                        if self._on_error == "raise":
                            raise InvariantError(
                                f"Invariant {inv.name!r} raised while checking "
                                f"call_id={step.call.call_id!r} at step {step_index}: {exc}"
                            ) from exc
                        _LOG.warning(
                            "invariant %r raised at step %d (call_id=%r); on_error=%s",
                            inv.name,
                            step_index,
                            step.call.call_id,
                            self._on_error,
                        )
                        if self._on_error == "skip":
                            continue
                        verdict = Verdict(
                            invariant=inv.name,
                            status=VerdictStatus.ABSTAIN,
                            call_id=step.call.call_id,
                            evidence=Evidence(
                                summary=f"invariant raised: {type(exc).__name__}: {exc}",
                                fields={"exception_type": type(exc).__name__},
                            ),
                        )
                    _validate_verdict(verdict, inv.name, step.call.call_id)
                    yield verdict
        finally:
            for inv in self._invariants:
                try:
                    inv.reset()
                except Exception:
                    _LOG.exception("invariant %r reset() raised; continuing", inv.name)


def _validate_verdict(verdict: Verdict, expected_name: str, expected_call_id: str) -> None:
    """Enforce that an invariant returned a well-formed verdict.

    A subclass bug (wrong invariant name, wrong call_id, FAIL without evidence)
    is a contract violation, not a user data error. Surface it eagerly so the
    offending subclass is easy to find.
    """
    if verdict.invariant != expected_name:
        raise InvariantError(
            f"Invariant {expected_name!r} returned a verdict labeled "
            f"{verdict.invariant!r}. Use `self._pass` / `self._fail` / "
            f"`self._abstain` to construct verdicts."
        )
    if verdict.call_id != expected_call_id:
        raise InvariantError(
            f"Invariant {expected_name!r} returned verdict for call_id "
            f"{verdict.call_id!r} but was checking {expected_call_id!r}."
        )
    if verdict.failed and verdict.evidence is None:
        raise InvariantError(
            f"Invariant {expected_name!r} returned FAIL without evidence. "
            f"Use `self._fail(call, summary, fields=...)`."
        )


__all__ = ["Harness", "Report"]
