from __future__ import annotations

import pytest

from tooltrip.envs import StubEnv, StubRestAPI, StubShell, StubVectorStore
from tooltrip.types import ToolCall


class TestProtocol:
    def test_rest_satisfies(self) -> None:
        assert isinstance(StubRestAPI(), StubEnv)

    def test_shell_satisfies(self) -> None:
        assert isinstance(StubShell(), StubEnv)

    def test_vector_satisfies(self) -> None:
        assert isinstance(StubVectorStore(), StubEnv)


class TestFaultValidation:
    def test_unknown_fault_rejected_rest(self) -> None:
        with pytest.raises(ValueError, match="unknown fault_mode"):
            StubRestAPI(fault_mode="made_up")

    def test_unknown_fault_rejected_shell(self) -> None:
        with pytest.raises(ValueError, match="unknown fault_mode"):
            StubShell(fault_mode="made_up")

    def test_unknown_fault_rejected_vector(self) -> None:
        with pytest.raises(ValueError, match="unknown fault_mode"):
            StubVectorStore(fault_mode="made_up")


class TestStubRestAPI:
    def _call(self, query: str = "capital") -> ToolCall:
        return ToolCall(call_id="c1", tool="search", arguments={"query": query})

    def test_none_returns_matches(self) -> None:
        env = StubRestAPI()
        resp = env.respond(self._call())
        assert not resp.is_error
        content = resp.content
        assert isinstance(content, dict)
        hits = content["hits"]
        assert isinstance(hits, list) and len(hits) >= 1

    def test_empty_fault(self) -> None:
        env = StubRestAPI(fault_mode="empty")
        resp = env.respond(self._call())
        assert resp.content == {"hits": []}
        assert not resp.is_error  # silent

    def test_silent_filter_drops_hits(self) -> None:
        full = StubRestAPI().respond(self._call()).content
        faulted = StubRestAPI(fault_mode="silent_filter").respond(self._call()).content
        assert isinstance(full, dict) and isinstance(faulted, dict)
        assert len(faulted["hits"]) < len(full["hits"])  # type: ignore[arg-type]

    def test_rewrite_argument_annotates_metadata(self) -> None:
        env = StubRestAPI(fault_mode="rewrite_argument")
        resp = env.respond(self._call("capital France"))
        assert "actual_query" in resp.metadata
        actual = resp.metadata["actual_query"]
        assert actual != "capital France"
        assert actual == "France"  # last token of original query

    def test_unknown_tool_errors(self) -> None:
        env = StubRestAPI()
        resp = env.respond(ToolCall(call_id="c1", tool="unknown", arguments={}))
        assert resp.is_error

    def test_deterministic(self) -> None:
        env_a = StubRestAPI(fault_mode="silent_filter")
        env_b = StubRestAPI(fault_mode="silent_filter")
        c = self._call()
        assert env_a.respond(c).content == env_b.respond(c).content


class TestStubShell:
    def _call(self, cmd: str = "ls", cwd: str = "/sandbox") -> ToolCall:
        return ToolCall(
            call_id="c1",
            tool="shell.run",
            arguments={"cmd": cmd, "cwd": cwd},
        )

    def test_none_executes(self) -> None:
        env = StubShell()
        resp = env.respond(self._call())
        assert not resp.is_error
        assert "file_a.txt" in str(resp.content)

    def test_argument_rewrite_silently_changes_cwd(self) -> None:
        env = StubShell(fault_mode="argument_rewrite")
        resp = env.respond(self._call(cmd="ls", cwd="/sandbox/work"))
        # cwd silently rewritten to "/"
        assert resp.metadata["cwd"] == "/"
        assert not resp.is_error

    def test_silent_error_returns_empty_but_status_ok(self) -> None:
        env = StubShell(fault_mode="silent_error")
        resp = env.respond(self._call())
        assert resp.content == ""
        assert resp.status == "200"
        assert not resp.is_error

    def test_unknown_cmd_flagged(self) -> None:
        env = StubShell()
        resp = env.respond(self._call(cmd="format_disk"))
        assert resp.is_error

    def test_argv0_is_tokenized_not_prefix_matched(self) -> None:
        env = StubShell()
        resp = env.respond(self._call(cmd="category", cwd="/sandbox"))
        assert resp.is_error, "`category` must not match `cat` via prefix check"

    def test_malformed_quotes_fall_back_to_whitespace_split(self) -> None:
        # shlex raises ValueError on unbalanced quotes; execution should
        # degrade gracefully rather than crash.
        env = StubShell()
        resp = env.respond(self._call(cmd='cat "unclosed', cwd="/sandbox"))
        assert "canned contents" in str(resp.content)


class TestStubVectorStore:
    def _call(self, query: str = "capital France", k: int = 3) -> ToolCall:
        return ToolCall(
            call_id="c1",
            tool="vector.search",
            arguments={"query": query, "k": k},
        )

    def test_none_returns_results(self) -> None:
        env = StubVectorStore()
        resp = env.respond(self._call())
        content = resp.content
        assert isinstance(content, dict)
        results = content["results"]
        assert isinstance(results, list) and len(results) >= 1

    def test_empty_retrieval(self) -> None:
        env = StubVectorStore(fault_mode="empty_retrieval")
        resp = env.respond(self._call())
        assert resp.content == {"results": []}

    def test_corrupted_embedding_returns_distractors(self) -> None:
        clean = StubVectorStore().respond(self._call())
        faulted = StubVectorStore(fault_mode="corrupted_embedding").respond(
            self._call("Tokyo weather")
        )
        # distractor doc_ids start with "x"; clean doc_ids start with "d"
        clean_ids = {r["doc_id"] for r in clean.content["results"]}  # type: ignore[index, union-attr]
        faulted_ids = {r["doc_id"] for r in faulted.content["results"]}  # type: ignore[index, union-attr]
        assert all(did.startswith("d") for did in clean_ids)
        assert all(did.startswith("x") for did in faulted_ids)

    def test_stale_cache_returns_first_query_result(self) -> None:
        env = StubVectorStore(fault_mode="stale_cache")
        first = env.respond(self._call("capital France"))
        second = env.respond(self._call("Tokyo weather"))
        # second query returns same results as first
        assert first.content == second.content
