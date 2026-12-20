from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tooltrip.adapters.inspect_ai import load_inspect_log, load_inspect_log_samples
from tooltrip.exceptions import TraceParseError


def _make_log(messages: list[dict[str, Any]], *, sample_id: str = "s0") -> dict[str, Any]:
    return {"samples": [{"id": sample_id, "messages": messages}]}


def _make_multi_log(samples: list[dict[str, Any]]) -> dict[str, Any]:
    return {"samples": samples}


def _tool_call(call_id: str, tool: str, arguments: dict[str, Any] | str) -> dict[str, Any]:
    return {
        "id": call_id,
        "function": {"name": tool, "arguments": arguments},
    }


class TestBasic:
    def test_single_tool_pair(self, tmp_path: Path) -> None:
        log = _make_log(
            [
                {"role": "user", "content": "find Paris"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tool_call("c0", "search", {"query": "Paris"})],
                },
                {"role": "tool", "tool_call_id": "c0", "content": {"hits": [1]}},
            ]
        )
        p = tmp_path / "log.json"
        p.write_text(json.dumps(log), encoding="utf-8")
        trace = load_inspect_log(p)
        assert len(trace) == 1
        step = trace.steps[0]
        assert step.call.tool == "search"
        assert step.call.call_id == "c0"
        assert step.call.arguments == {"query": "Paris"}
        assert step.response.content == {"hits": [1]}
        assert trace.trace_id == "s0"

    def test_openai_style_json_string_arguments(self, tmp_path: Path) -> None:
        log = _make_log(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tool_call("c0", "search", json.dumps({"query": "x"}))],
                },
                {"role": "tool", "tool_call_id": "c0", "content": "ok"},
            ]
        )
        p = tmp_path / "log.json"
        p.write_text(json.dumps(log), encoding="utf-8")
        trace = load_inspect_log(p)
        assert trace.steps[0].call.arguments == {"query": "x"}

    def test_two_sequential_calls(self, tmp_path: Path) -> None:
        log = _make_log(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tool_call("c0", "search", {"q": "a"})],
                },
                {"role": "tool", "tool_call_id": "c0", "content": {"hits": []}},
                {
                    "role": "assistant",
                    "content": "Nothing found.",
                    "tool_calls": [_tool_call("c1", "search", {"q": "b"})],
                },
                {"role": "tool", "tool_call_id": "c1", "content": {"hits": [1]}},
            ]
        )
        p = tmp_path / "log.json"
        p.write_text(json.dumps(log), encoding="utf-8")
        trace = load_inspect_log(p)
        assert len(trace) == 2
        # Intermediate assistant text attaches to the previous step.
        assert trace.steps[0].agent_text_after == "Nothing found."

    def test_text_as_list_parts(self, tmp_path: Path) -> None:
        log = _make_log(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tool_call("c0", "search", {"q": "a"})],
                },
                {"role": "tool", "tool_call_id": "c0", "content": {}},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Hello"},
                        {"type": "text", "text": "world."},
                    ],
                },
            ]
        )
        p = tmp_path / "log.json"
        p.write_text(json.dumps(log), encoding="utf-8")
        trace = load_inspect_log(p)
        assert trace.steps[0].agent_text_after == "Hello\nworld."

    def test_is_error_flag(self, tmp_path: Path) -> None:
        log = _make_log(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tool_call("c0", "shell", {"cmd": "ls"})],
                },
                {
                    "role": "tool",
                    "tool_call_id": "c0",
                    "content": "permission denied",
                    "error": "EACCES",
                },
            ]
        )
        p = tmp_path / "log.json"
        p.write_text(json.dumps(log), encoding="utf-8")
        trace = load_inspect_log(p)
        assert trace.steps[0].response.is_error is True

    def test_explicit_trace_id_wins(self, tmp_path: Path) -> None:
        log = _make_log(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tool_call("c0", "search", {})],
                },
                {"role": "tool", "tool_call_id": "c0", "content": None},
            ]
        )
        p = tmp_path / "log.json"
        p.write_text(json.dumps(log), encoding="utf-8")
        trace = load_inspect_log(p, trace_id="override")
        assert trace.trace_id == "override"


class TestErrors:
    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(TraceParseError, match="Could not read"):
            load_inspect_log(tmp_path / "nope.json")

    def test_invalid_json(self, tmp_path: Path) -> None:
        p = tmp_path / "log.json"
        p.write_text("{ nope", encoding="utf-8")
        with pytest.raises(TraceParseError, match="invalid JSON"):
            load_inspect_log(p)

    def test_no_samples(self, tmp_path: Path) -> None:
        p = tmp_path / "log.json"
        p.write_text(json.dumps({"samples": []}), encoding="utf-8")
        with pytest.raises(TraceParseError, match="no `samples`"):
            load_inspect_log(p)

    def test_sample_index_out_of_range(self, tmp_path: Path) -> None:
        log = _make_log([])
        p = tmp_path / "log.json"
        p.write_text(json.dumps(log), encoding="utf-8")
        with pytest.raises(TraceParseError, match="out of range"):
            load_inspect_log(p, sample_index=5)

    def test_unmatched_tool_call(self, tmp_path: Path) -> None:
        log = _make_log(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tool_call("c0", "search", {})],
                },
                # no tool response for c0
            ]
        )
        p = tmp_path / "log.json"
        p.write_text(json.dumps(log), encoding="utf-8")
        with pytest.raises(TraceParseError, match="no matching response"):
            load_inspect_log(p)

    def test_tool_message_unknown_call_id(self, tmp_path: Path) -> None:
        log = _make_log(
            [
                {"role": "tool", "tool_call_id": "ghost", "content": "ignored"},
            ]
        )
        p = tmp_path / "log.json"
        p.write_text(json.dumps(log), encoding="utf-8")
        with pytest.raises(TraceParseError, match="unknown tool_call_id"):
            load_inspect_log(p)

    def test_tool_call_missing_function_name(self, tmp_path: Path) -> None:
        log = _make_log(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c0", "function": {"arguments": {}}}],
                },
                {"role": "tool", "tool_call_id": "c0", "content": None},
            ]
        )
        p = tmp_path / "log.json"
        p.write_text(json.dumps(log), encoding="utf-8")
        with pytest.raises(TraceParseError, match=r"function\.name"):
            load_inspect_log(p)

    def test_bad_arguments_string_errors(self, tmp_path: Path) -> None:
        log = _make_log(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tool_call("c0", "search", "{ not json")],
                },
                {"role": "tool", "tool_call_id": "c0", "content": None},
            ]
        )
        p = tmp_path / "log.json"
        p.write_text(json.dumps(log), encoding="utf-8")
        with pytest.raises(TraceParseError, match="unparseable arguments"):
            load_inspect_log(p)


class TestMultiSample:
    def _sample(self, sample_id: str, call_id: str, tool: str) -> dict[str, Any]:
        return {
            "id": sample_id,
            "messages": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tool_call(call_id, tool, {"q": "x"})],
                },
                {"role": "tool", "tool_call_id": call_id, "content": {"ok": True}},
            ],
        }

    def test_returns_one_trace_per_sample(self, tmp_path: Path) -> None:
        doc = _make_multi_log(
            [
                self._sample("s0", "c0", "search"),
                self._sample("s1", "c0", "shell"),
                self._sample("s2", "c0", "vector"),
            ]
        )
        p = tmp_path / "log.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        traces = load_inspect_log_samples(p)
        assert len(traces) == 3
        assert [t.trace_id for t in traces] == ["s0", "s1", "s2"]
        assert [t.steps[0].call.tool for t in traces] == ["search", "shell", "vector"]

    def test_empty_samples_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "log.json"
        p.write_text(json.dumps({"samples": []}), encoding="utf-8")
        with pytest.raises(TraceParseError, match="no `samples`"):
            load_inspect_log_samples(p)

    def test_load_inspect_log_still_defaults_to_first(self, tmp_path: Path) -> None:
        doc = _make_multi_log(
            [
                self._sample("s0", "c0", "search"),
                self._sample("s1", "c0", "shell"),
            ]
        )
        p = tmp_path / "log.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        trace = load_inspect_log(p)
        assert trace.trace_id == "s0"
