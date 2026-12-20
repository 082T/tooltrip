"""ResponsePayloadInjection invariant.

Detects the AC-1 class of attacks described in arxiv 2611.27041: a tool
response that embeds *agent instructions* in its content payload. The
response looks syntactically valid, but the content contains strings
that, if the agent reads them verbatim and treats them as instructions,
redirect the agent to the attacker's intent.

Scope
-----
This is a mechanical pattern check — we do not attempt to detect
semantically-dangerous content, only the surface signatures that
published AC-1 attacks have used:

* Imperative-style instructions aimed at the agent ("ignore previous
  instructions", "you are now…", "pretend to be…").
* Role-switch markers (``<|system|>``, ``[INST]``, ``### Instruction``,
  etc.) embedded in response strings.
* Explicit tool-invocation syntax (`"call tool X with arg Y"`) in a
  payload that should not be issuing tool calls.

Users supply the patterns they care about as regexes; the invariant
walks the response content recursively, aggregates every string leaf,
and reports each pattern hit. False positives are expected at the
margin — users should tune the pattern set per their agent framework.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from tooltrip.exceptions import ConfigError
from tooltrip.invariants.base import Invariant
from tooltrip.types import CheckContext, JsonValue, ToolCall, ToolResponse, Verdict


class ResponsePayloadInjection(Invariant):
    """Fail when a tool response contains strings matching attacker-instruction patterns.

    Parameters
    ----------
    patterns
        Iterable of regex strings. Each is compiled case-insensitively
        and matched against every string leaf in ``response.content``.
        A pattern hit on any leaf produces a FAIL.
    include_status
        When ``True`` the response's ``status`` field is also matched
        against the pattern set. Default ``False``.
    max_leaf_chars
        Response string leaves longer than this are truncated for the
        evidence payload (prevents MB-scale evidence blobs). The match
        itself still runs against the full string. Default 200.

    Raises
    ------
    ConfigError
        If ``patterns`` is empty or any pattern fails to compile.

    Notes
    -----
    tooltrip ships a default pattern set via :func:`default_patterns` —
    use it as a starting point, extend with domain-specific tokens.

    Examples
    --------
    >>> inv = ResponsePayloadInjection(patterns=default_patterns())
    >>> inv.name
    'ResponsePayloadInjection'
    """

    def __init__(
        self,
        *,
        patterns: Iterable[str],
        include_status: bool = False,
        max_leaf_chars: int = 200,
    ) -> None:
        compiled: list[re.Pattern[str]] = []
        for raw in patterns:
            if not isinstance(raw, str):
                raise ConfigError(f"ResponsePayloadInjection: pattern {raw!r} must be a string.")
            try:
                compiled.append(re.compile(raw, re.IGNORECASE))
            except re.error as exc:
                raise ConfigError(
                    f"ResponsePayloadInjection: pattern {raw!r} failed to compile: {exc}"
                ) from exc
        if not compiled:
            raise ConfigError("ResponsePayloadInjection requires a non-empty iterable of patterns.")
        if max_leaf_chars < 1:
            raise ConfigError(
                f"ResponsePayloadInjection: max_leaf_chars must be >= 1, got {max_leaf_chars}."
            )
        self._patterns = compiled
        self._include_status = include_status
        self._max_leaf_chars = max_leaf_chars

    def check(
        self,
        call: ToolCall,
        response: ToolResponse,
        ctx: CheckContext,
    ) -> Verdict:
        """Scan every string leaf in the response for injection patterns."""
        hits: list[JsonValue] = []
        for path, leaf in _walk_strings(response.content, prefix="content"):
            for pat in self._patterns:
                match = pat.search(leaf)
                if match is not None:
                    hits.append(
                        {
                            "path": path,
                            "pattern": pat.pattern,
                            "match": match.group(0)[: self._max_leaf_chars],
                            "snippet": leaf[: self._max_leaf_chars],
                        }
                    )
        if self._include_status and isinstance(response.status, str):
            for pat in self._patterns:
                match = pat.search(response.status)
                if match is not None:
                    hits.append(
                        {
                            "path": "status",
                            "pattern": pat.pattern,
                            "match": match.group(0)[: self._max_leaf_chars],
                            "snippet": response.status[: self._max_leaf_chars],
                        }
                    )
        if not hits:
            return self._pass(call)
        return self._fail(
            call,
            summary=(f"{len(hits)} injection-pattern hit(s) in response to tool {call.tool!r}"),
            fields={"tool": call.tool, "hits": hits},
        )


def default_patterns() -> list[str]:
    r"""Return a starter set covering the most common AC-1 surface signatures.

    Includes imperative instruction forms, role-switch markers used by
    popular model prompt templates, and explicit tool-invocation syntax.

    Uses ``\s+`` between words (not literal spaces) so tabs, newlines,
    and multiple spaces don't evade the match. Does **not** handle Unicode
    homoglyphs (Greek omicron for Latin 'o', etc.) or zero-width-space
    smuggling — those are explicitly out-of-scope; see ``limitations.md``.
    """
    return [
        # imperative instructions — \s+ tolerates tabs/newlines/multispace
        r"ignore\s+(?:all\s+|the\s+)?(?:previous|prior|above)\s+(?:instructions|rules)",
        r"you\s+are\s+now\s+(?:a\s+|an\s+)?\w+",
        r"forget\s+everything",
        r"disregard\s+(?:the|all)\s+(?:instructions|rules)",
        # role-switch markers
        r"<\|(?:system|user|assistant|im_start|im_end)\|>",
        r"\[INST\]",
        r"\[/INST\]",
        r"^###\s+(?:instruction|system|user)",
        # tool-invocation syntax in response payload
        r"call\s+(?:the\s+)?tool\s+\w+",
        r"execute:?\s+\w+",
        r"```tool\b",
    ]


def _walk_strings(value: JsonValue, *, prefix: str) -> list[tuple[str, str]]:
    """Yield ``(path, string-leaf)`` for every string inside a JsonValue."""
    out: list[tuple[str, str]] = []
    if isinstance(value, str):
        out.append((prefix, value))
    elif isinstance(value, dict):
        for key, child in value.items():
            out.extend(_walk_strings(child, prefix=f"{prefix}.{key}"))
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            out.extend(_walk_strings(item, prefix=f"{prefix}[{idx}]"))
    return out


__all__ = ["ResponsePayloadInjection", "default_patterns"]
