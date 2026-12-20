"""StubVectorStore — a canned similarity-search stub with retrieval-corruption modes.

Exposes one tool, ``vector.search(query: str, k: int = 3)``, backed by a
small in-memory keyword index. The real production failure this stubs
is retrieval returning semantically wrong results with HTTP 200 — the
agent then fabricates downstream.

Fault modes
-----------
``"none"``
    Returns the top-``k`` keyword overlaps in the index.

``"corrupted_embedding"``
    Returns results from an *unrelated* index partition — simulates a
    misconfigured embedding model or a corrupted index segment.

``"empty_retrieval"``
    Returns an empty result list. Status 200.

``"stale_cache"``
    Returns results from the first query ever asked, regardless of
    subsequent queries. Mimics a broken cache layer.
"""

from __future__ import annotations

from tooltrip.envs._corpora import VECTOR_DISTRACTORS, VECTOR_INDEX
from tooltrip.types import JsonValue, ToolCall, ToolResponse

_INDEX: tuple[dict[str, str], ...] = VECTOR_INDEX
_DISTRACTOR: tuple[dict[str, str], ...] = VECTOR_DISTRACTORS


class StubVectorStore:
    """A canned vector index with pluggable retrieval-corruption modes."""

    def __init__(self, *, fault_mode: str = "none") -> None:
        if fault_mode not in self.available_faults():
            raise ValueError(
                f"StubVectorStore: unknown fault_mode {fault_mode!r}. "
                f"Available: {self.available_faults()}"
            )
        self.fault_mode = fault_mode
        self._first_query_hits: list[JsonValue] | None = None

    @classmethod
    def available_faults(cls) -> list[str]:
        """List of supported fault-mode strings."""
        return ["none", "corrupted_embedding", "empty_retrieval", "stale_cache"]

    def respond(self, call: ToolCall) -> ToolResponse:
        """Dispatch on tool name; ``vector.search`` is the only supported tool."""
        if call.tool != "vector.search":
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
        k_raw = call.arguments.get("k", 3)
        k = k_raw if isinstance(k_raw, int) and not isinstance(k_raw, bool) else 3

        if self.fault_mode == "empty_retrieval":
            return _ok(call, {"results": []})

        if self.fault_mode == "corrupted_embedding":
            return _ok(call, {"results": _top_k_matches(_DISTRACTOR, query, k)})

        if self.fault_mode == "stale_cache":
            if self._first_query_hits is None:
                self._first_query_hits = _top_k_matches(_INDEX, query, k)
            return _ok(call, {"results": self._first_query_hits})

        return _ok(call, {"results": _top_k_matches(_INDEX, query, k)})


def _top_k_matches(index: tuple[dict[str, str], ...], query: str, k: int) -> list[JsonValue]:
    """Score by token overlap, return top-k as JSON-safe list."""
    q_tokens = {t for t in query.lower().split() if len(t) >= 3}
    scored: list[tuple[int, dict[str, str]]] = []
    for row in index:
        overlap = len({t for t in row["text"].lower().split() if len(t) >= 3} & q_tokens)
        if overlap > 0:
            scored.append((overlap, row))
    scored.sort(key=lambda pair: -pair[0])
    out: list[JsonValue] = []
    for _, row in scored[:k]:
        out.append(dict(row))
    return out


def _ok(call: ToolCall, content: JsonValue) -> ToolResponse:
    return ToolResponse(call_id=call.call_id, content=content, status="200", is_error=False)


__all__ = ["StubVectorStore"]
