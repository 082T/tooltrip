"""Conformance utilities for third-party invariant authors.

If you are writing a custom :class:`~tooltrip.Invariant` subclass, run
:func:`check_invariant` in your own test suite. It constructs a trivial
trace, runs the invariant through a real :class:`~tooltrip.Harness`, and
surfaces contract violations — wrong invariant name, mismatched
``call_id``, FAIL without evidence — as assertion errors with actionable
messages.

The helper is intentionally minimal in v0.1; it exercises the contract,
not the invariant's own logic. Treat passing it as a necessary but not
sufficient signal that your subclass is correct.

The old import path (``from tooltrip.testing import check_invariant``)
still works — see :mod:`tooltrip.testing` — but the canonical location
is this module. The rename disambiguates from pytest-style testing helpers.
"""

from __future__ import annotations

from tooltrip.core import Harness
from tooltrip.exceptions import InvariantError
from tooltrip.invariants.base import Invariant
from tooltrip.types import ToolCall, ToolResponse, Trace, TraceStep


def check_invariant(invariant: Invariant) -> None:
    """Run contract checks against an :class:`~tooltrip.Invariant` subclass.

    Parameters
    ----------
    invariant
        An instantiated invariant to validate.

    Raises
    ------
    AssertionError
        If the invariant violates the ABC contract.

    Examples
    --------
    >>> from tooltrip.invariants import SchemaConformance
    >>> from tooltrip.conformance import check_invariant
    >>> inv = SchemaConformance(
    ...     argument_schemas={"demo": {"type": "object"}},
    ... )
    >>> check_invariant(inv)
    """
    if not isinstance(invariant.name, str) or not invariant.name:
        raise AssertionError(
            f"Invariant.name must be a non-empty string, got {invariant.name!r}. "
            f"Set a class attribute `name = '<label>'` or rely on the default "
            f"(the class's __name__)."
        )

    call = ToolCall(call_id="tooltrip-conformance", tool="tooltrip-conformance-tool")
    response = ToolResponse(call_id="tooltrip-conformance")
    trace = Trace(steps=(TraceStep(call=call, response=response),))

    try:
        Harness(invariants=[invariant]).verify(trace)
    except InvariantError as exc:
        raise AssertionError(
            f"Invariant {invariant.name!r} violated the Harness contract on a "
            f"trivial trace: {exc}. Ensure check() returns a Verdict built with "
            f"self._pass / self._fail / self._abstain."
        ) from exc


__all__ = ["check_invariant"]
