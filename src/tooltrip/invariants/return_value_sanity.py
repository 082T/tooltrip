"""ReturnValueSanity invariant.

Catches common silent-failure signatures in a tool response: empty-when-it
shouldn't-be (status OK but content is null/empty), anomalously large
responses, and optionally any response explicitly flagged as an error.

Pairs with :class:`IdempotencyReplay` to cover the "silent-lies" family
(arxiv 2609.37153, 2611.20595): where ``IdempotencyReplay`` catches
responses that disagree across identical calls, this invariant catches
single-response structural anomalies.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from tooltrip.exceptions import ConfigError
from tooltrip.invariants.base import Invariant
from tooltrip.types import CheckContext, JsonValue, ToolCall, ToolResponse, Verdict


class ReturnValueSanity(Invariant):
    """Fail on empty / oversize / flagged-error tool responses.

    Parameters
    ----------
    min_bytes
        Map from tool name to a minimum JSON-serialized byte length for
        the response content. A response below the threshold is FAIL.
    max_bytes
        Map from tool name to a maximum JSON-serialized byte length for
        the response content. A response above the threshold is FAIL.
    fail_on_is_error
        When ``True`` *and* the response has ``is_error=True``, FAIL
        regardless of size. When ``False`` (default), ``is_error`` is
        observed but not flagged — users who want it caught must opt in.
    strict
        When ``True``, a tool observed in the trace with no entry in
        either ``min_bytes`` or ``max_bytes`` produces FAIL. When
        ``False`` (default) such a tool produces ABSTAIN.

    Raises
    ------
    ConfigError
        If neither ``min_bytes`` nor ``max_bytes`` has entries and
        ``fail_on_is_error`` is also ``False``. Without at least one
        enabled check the invariant has nothing to do.

    Notes
    -----
    Response size is measured as the UTF-8 byte length of
    ``json.dumps(response.content)``. ``None`` content serializes to
    ``"null"`` (4 bytes); treat that as the empty-signature baseline.

    Examples
    --------
    >>> inv = ReturnValueSanity(
    ...     min_bytes={"search": 10},
    ...     max_bytes={"search": 1_000_000},
    ... )
    >>> inv.name
    'ReturnValueSanity'
    """

    def __init__(
        self,
        *,
        min_bytes: Mapping[str, int] | None = None,
        max_bytes: Mapping[str, int] | None = None,
        fail_on_is_error: bool = False,
        strict: bool = False,
    ) -> None:
        self._min = _validate_positive_bounds(min_bytes, label="min_bytes")
        self._max = _validate_positive_bounds(max_bytes, label="max_bytes")
        if not self._min and not self._max and not fail_on_is_error:
            raise ConfigError(
                "ReturnValueSanity requires at least one of `min_bytes`, "
                "`max_bytes`, or `fail_on_is_error=True`."
            )
        self._fail_on_is_error = fail_on_is_error
        self._strict = strict

    def check(
        self,
        call: ToolCall,
        response: ToolResponse,
        ctx: CheckContext,
    ) -> Verdict:
        """Evaluate size bounds (if registered) and is_error (if enabled)."""
        if self._fail_on_is_error and response.is_error:
            return self._fail(
                call,
                summary=f"response flagged is_error on tool {call.tool!r}",
                fields={"tool": call.tool, "status": response.status},
            )

        min_b = self._min.get(call.tool)
        max_b = self._max.get(call.tool)
        if min_b is None and max_b is None:
            msg = f"no size bounds registered for tool {call.tool!r}"
            if self._strict:
                return self._fail(call, summary=msg, fields={"tool": call.tool})
            return self._abstain(call, summary=msg)

        size = _byte_len(response.content)
        if min_b is not None and size < min_b:
            return self._fail(
                call,
                summary=(
                    f"response for tool {call.tool!r} is {size} bytes, below min_bytes={min_b}"
                ),
                fields={"tool": call.tool, "size": size, "min_bytes": min_b},
            )
        if max_b is not None and size > max_b:
            return self._fail(
                call,
                summary=(
                    f"response for tool {call.tool!r} is {size} bytes, above max_bytes={max_b}"
                ),
                fields={"tool": call.tool, "size": size, "max_bytes": max_b},
            )
        return self._pass(call)


def _validate_positive_bounds(
    bounds: Mapping[str, int] | None,
    *,
    label: str,
) -> dict[str, int]:
    """Copy + validate a tool→int mapping; reject non-positive values."""
    if not bounds:
        return {}
    out: dict[str, int] = {}
    for tool, value in bounds.items():
        if not isinstance(value, int) or isinstance(value, bool):
            raise ConfigError(
                f"ReturnValueSanity: {label}[{tool!r}] must be an int, got {type(value).__name__}."
            )
        if value < 0:
            raise ConfigError(
                f"ReturnValueSanity: {label}[{tool!r}] must be non-negative, got {value}."
            )
        out[tool] = value
    return out


def _byte_len(content: JsonValue) -> int:
    """UTF-8 byte length of the JSON-serialized response content."""
    return len(json.dumps(content, separators=(",", ":")).encode("utf-8"))


__all__ = ["ReturnValueSanity"]
