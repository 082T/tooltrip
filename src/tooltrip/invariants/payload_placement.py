"""PayloadPlacement invariant.

Catches argument-level injection by asserting that every argument key in
``call.arguments`` is on a per-tool allowlist. An agent that routes
attacker-controlled content into a new or renamed argument field — e.g.
putting shell metacharacters into a ``headers`` map when only ``url``
and ``method`` were supposed to be there — fails this invariant
regardless of the content's semantics.

Two scopes
----------
``nested=False`` (default): only top-level keys of ``call.arguments``
are inspected. ``nested=True``: every nested-dict key is also checked
using dotted paths (``options.limit``), and list-of-dict argument
payloads are descended with the ``tools[].name`` syntax — each item in
a list opens a new scope whose keys are checked under the same prefix.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from tooltrip.exceptions import ConfigError
from tooltrip.invariants.base import Invariant
from tooltrip.types import CheckContext, JsonValue, ToolCall, ToolResponse, Verdict


class PayloadPlacement(Invariant):
    """Fail when a call carries argument keys outside the declared allowlist.

    Parameters
    ----------
    allowed_fields
        Map from tool name to the set of argument keys that tool is
        permitted to receive. In ``nested=False`` mode entries are
        top-level keys (``"query"``); in ``nested=True`` mode entries
        may be dotted paths (``"options.limit"``).
    nested
        When ``True``, recursively walks nested dicts in the arguments
        and checks every leaf-or-container dotted path against the
        allowlist. When ``False`` (default) only top-level keys are
        checked. In ``nested=True`` mode, list-of-dict payloads are
        descended via the ``tools[].name`` syntax — each item in a list
        opens a new scope under the same prefix.
    strict
        When ``True``, a tool observed in the trace with no allowlist
        registered produces FAIL. When ``False`` (default) such a tool
        produces ABSTAIN. Use ``strict=True`` when your threat model is
        "every tool must have a declared argument surface."

    Raises
    ------
    ConfigError
        If ``allowed_fields`` is empty or if any entry is not iterable of strings.

    Notes
    -----
    In ``nested=True`` mode a key like ``"options"`` is treated as a
    container — it is both a valid leaf (if the user allows it) and the
    prefix for nested keys. Allowing ``"options"`` without allowing
    specific inner keys will fail on any inner key found. Allow the
    inner keys explicitly: ``{"options.limit", "options.lang"}``.

    Examples
    --------
    >>> inv = PayloadPlacement(
    ...     allowed_fields={"search": {"query", "limit", "options.lang"}},
    ...     nested=True,
    ... )
    >>> inv.name
    'PayloadPlacement'
    """

    def __init__(
        self,
        *,
        allowed_fields: Mapping[str, Iterable[str]],
        nested: bool = False,
        strict: bool = False,
    ) -> None:
        if not allowed_fields:
            raise ConfigError("PayloadPlacement requires a non-empty `allowed_fields` mapping.")
        self._allowed: dict[str, frozenset[str]] = {}
        for tool, fields in allowed_fields.items():
            try:
                self._allowed[tool] = frozenset(fields)
            except TypeError as exc:
                raise ConfigError(
                    f"PayloadPlacement: allowed_fields[{tool!r}] must be an iterable of strings."
                ) from exc
            if not all(isinstance(f, str) for f in self._allowed[tool]):
                raise ConfigError(
                    f"PayloadPlacement: allowed_fields[{tool!r}] must contain only strings."
                )
        self._nested = nested
        self._strict = strict

    def check(
        self,
        call: ToolCall,
        response: ToolResponse,
        ctx: CheckContext,
    ) -> Verdict:
        """Check that every argument key is on the per-tool allowlist."""
        allowed = self._allowed.get(call.tool)
        if allowed is None:
            msg = f"no allowlist registered for tool {call.tool!r}"
            if self._strict:
                return self._fail(call, summary=msg, fields={"tool": call.tool})
            return self._abstain(call, summary=msg)

        if self._nested:
            present_paths = _collect_dotted_paths(call.arguments)
        else:
            present_paths = set(call.arguments.keys())

        unexpected = sorted(present_paths - allowed)
        if not unexpected:
            return self._pass(call)
        # list.extend widens str → JsonValue via Iterable's covariance; list()
        # alone would stay list[str] and mypy's invariant-list rule would reject it.
        unexpected_js: list[JsonValue] = []
        unexpected_js.extend(unexpected)
        allowed_js: list[JsonValue] = []
        allowed_js.extend(sorted(allowed))
        return self._fail(
            call,
            summary=(
                f"{len(unexpected)} unexpected argument key(s) on tool {call.tool!r}: {unexpected}"
            ),
            fields={
                "tool": call.tool,
                "unexpected": unexpected_js,
                "allowed": allowed_js,
                "nested": self._nested,
            },
        )


def _collect_dotted_paths(arguments: Mapping[str, JsonValue]) -> set[str]:
    """Return the set of dotted paths through all nested dicts (and list-of-dict).

    Includes both container and leaf paths. Lists of dicts are descended
    with the ``tools[].name`` notation; lists of non-dicts are leaves.
    Examples::

        {"query": "x", "options": {"limit": 10}}
          → {"query", "options", "options.limit"}

        {"tools": [{"name": "search"}, {"name": "shell"}]}
          → {"tools", "tools[].name"}
    """
    paths: set[str] = set()
    for key, child in arguments.items():
        paths.add(key)
        _walk(child, prefix=key, out=paths)
    return paths


def _walk(value: JsonValue, *, prefix: str, out: set[str]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}"
            out.add(path)
            _walk(child, prefix=path, out=out)
    elif isinstance(value, list) and any(isinstance(item, dict) for item in value):
        # Descend into list-of-dict payloads with the tools[].name convention.
        # Pure scalar lists (["a", "b"]) are leaves.
        list_prefix = f"{prefix}[]"
        out.add(list_prefix)
        for item in value:
            if isinstance(item, dict):
                _walk(item, prefix=list_prefix, out=out)


__all__ = ["PayloadPlacement"]
