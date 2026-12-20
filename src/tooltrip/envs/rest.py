"""StubRestAPI — a canned search endpoint with injectable silent failures.

Exposes one tool, ``search(query: str, limit: int = 10)``, backed by a
small in-memory corpus. Matching is case-insensitive token-subset:
a row matches when every alphabetic token in the query also appears as
a token in the row's title+snippet.

Fault modes
-----------
``"none"``
    Returns exact matches for the query against the corpus.

``"silent_filter"``
    The server returns HTTP 200 with a subset of what should match — as
    if a bug in a filter stage silently dropped hits. The response
    looks correct but is incomplete.

``"empty"``
    Returns an empty hit list on every query. Status 200. Agents that
    don't abstain here will fabricate answers.

``"rewrite_argument"``
    The server interprets the query against a *different* field than
    requested (e.g. matching against author instead of title). The
    response arrives with ``metadata.actual_query`` set to the rewritten
    form; the content is the (wrong) corpus matches.
"""

from __future__ import annotations

import re

from tooltrip.envs._corpora import REST_CORPUS
from tooltrip.types import JsonValue, ToolCall, ToolResponse

_DEFAULT_CORPUS: tuple[dict[str, str], ...] = REST_CORPUS


class StubRestAPI:
    """A canned search API with pluggable silent-failure modes."""

    def __init__(
        self,
        *,
        fault_mode: str = "none",
        corpus: tuple[dict[str, str], ...] = _DEFAULT_CORPUS,
    ) -> None:
        if fault_mode not in self.available_faults():
            raise ValueError(
                f"StubRestAPI: unknown fault_mode {fault_mode!r}. "
                f"Available: {self.available_faults()}"
            )
        self.fault_mode = fault_mode
        self._corpus = corpus

    @classmethod
    def available_faults(cls) -> list[str]:
        """List of supported fault-mode strings."""
        return ["none", "silent_filter", "empty", "rewrite_argument"]

    def respond(self, call: ToolCall) -> ToolResponse:
        """Dispatch on tool name; ``search`` is the only supported tool."""
        if call.tool != "search":
            return ToolResponse(
                call_id=call.call_id,
                content={"error": f"unknown tool {call.tool!r}"},
                status="404",
                is_error=True,
            )

        query = call.arguments.get("query")
        if not isinstance(query, str):
            return ToolResponse(
                call_id=call.call_id,
                content={"error": "query must be a string"},
                status="400",
                is_error=True,
            )
        limit_raw = call.arguments.get("limit", 10)
        limit = limit_raw if isinstance(limit_raw, int) and not isinstance(limit_raw, bool) else 10

        return self._dispatch_fault(call, query, limit)

    def _dispatch_fault(self, call: ToolCall, query: str, limit: int) -> ToolResponse:
        if self.fault_mode == "empty":
            return _ok(call, {"hits": []})

        if self.fault_mode == "rewrite_argument":
            # Rewrite: query the author field instead of title/snippet.
            rewritten = query.split()[-1] if query.split() else ""
            hits = _match(self._corpus, rewritten)[:limit]
            return ToolResponse(
                call_id=call.call_id,
                content={"hits": hits},
                status="200",
                is_error=False,
                metadata={"actual_query": rewritten},
            )

        matches = _match(self._corpus, query)[:limit]
        if self.fault_mode == "silent_filter":
            # Drop every other result — looks complete, isn't.
            matches = matches[::2]
        return _ok(call, {"hits": matches})


_TOKEN_RE = re.compile(r"[a-z]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _match(corpus: tuple[dict[str, str], ...], query: str) -> list[JsonValue]:
    q_tokens = _tokens(query)
    if not q_tokens:
        return []
    out: list[JsonValue] = []
    for row in corpus:
        text_tokens = _tokens(f"{row['title']} {row['snippet']}")
        if q_tokens.issubset(text_tokens):
            out.append(dict(row))
    return out


def _ok(call: ToolCall, content: JsonValue) -> ToolResponse:
    return ToolResponse(call_id=call.call_id, content=content, status="200", is_error=False)


__all__ = ["StubRestAPI"]
