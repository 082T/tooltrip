"""Verify the agent_text_after field round-trips through TraceStep and the JSONL adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tooltrip.adapters.plain import load_jsonl, save_jsonl
from tooltrip.exceptions import TraceParseError
from tooltrip.types import ToolCall, ToolResponse, Trace, TraceStep


class TestTraceStepField:
    def test_default_is_none(self) -> None:
        step = TraceStep(
            call=ToolCall(call_id="c1", tool="x"),
            response=ToolResponse(call_id="c1"),
        )
        assert step.agent_text_after is None

    def test_explicit_value_accepted(self) -> None:
        step = TraceStep(
            call=ToolCall(call_id="c1", tool="x"),
            response=ToolResponse(call_id="c1"),
            agent_text_after="hello",
        )
        assert step.agent_text_after == "hello"


class TestJsonlRoundTrip:
    def test_round_trip(self, tmp_path: Path) -> None:
        trace = Trace(
            trace_id="t",
            steps=(
                TraceStep(
                    call=ToolCall(call_id="c1", tool="search"),
                    response=ToolResponse(call_id="c1", content="ref"),
                    agent_text_after="A conclusion.",
                ),
            ),
        )
        path = tmp_path / "t.jsonl"
        save_jsonl(trace, path)
        loaded = load_jsonl(path, trace_id="t")
        assert loaded == trace

    def test_null_not_written(self, tmp_path: Path) -> None:
        trace = Trace(
            trace_id="t",
            steps=(
                TraceStep(
                    call=ToolCall(call_id="c1", tool="search"),
                    response=ToolResponse(call_id="c1"),
                ),
            ),
        )
        path = tmp_path / "t.jsonl"
        save_jsonl(trace, path)
        record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        assert "agent_text_after" not in record

    def test_non_string_type_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "t.jsonl"
        path.write_text(
            json.dumps({"call_id": "c1", "tool": "x", "agent_text_after": 42}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(TraceParseError, match="string or null"):
            load_jsonl(path)
