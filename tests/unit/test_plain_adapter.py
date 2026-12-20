from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tooltrip.adapters.plain import load_jsonl, save_jsonl
from tooltrip.exceptions import TraceParseError
from tooltrip.types import ToolCall, ToolResponse, Trace, TraceStep


def _trace_a() -> Trace:
    return Trace(
        trace_id="t",
        steps=(
            TraceStep(
                call=ToolCall(
                    call_id="c0",
                    tool="search",
                    arguments={"q": "hi"},
                    timestamp=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
                ),
                response=ToolResponse(
                    call_id="c0",
                    content={"hits": [1, 2, 3]},
                    status="ok",
                ),
            ),
            TraceStep(
                call=ToolCall(call_id="c1", tool="shell.run", arguments={"cmd": "ls"}),
                response=ToolResponse(call_id="c1", content="", is_error=True, status="error"),
            ),
        ),
    )


class TestRoundTrip:
    def test_save_then_load_equal(self, tmp_path: Path) -> None:
        trace = _trace_a()
        path = tmp_path / "trace.jsonl"
        save_jsonl(trace, path)
        loaded = load_jsonl(path, trace_id="t")
        assert loaded == trace

    def test_file_has_two_lines(self, tmp_path: Path) -> None:
        trace = _trace_a()
        path = tmp_path / "trace.jsonl"
        save_jsonl(trace, path)
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2

    def test_lines_are_valid_json(self, tmp_path: Path) -> None:
        trace = _trace_a()
        path = tmp_path / "trace.jsonl"
        save_jsonl(trace, path)
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            assert "call_id" in record

    def test_response_timestamp_not_round_tripped(self, tmp_path: Path) -> None:
        # Documented contract: the flat JSONL carries ONE per-step
        # timestamp attached to the call. Response timestamps are
        # intentionally dropped on save — richer formats (inspect_ai,
        # otel) preserve them. This test pins that contract so a
        # future change can't silently start round-tripping it.
        trace = Trace(
            trace_id="t",
            steps=(
                TraceStep(
                    call=ToolCall(
                        call_id="c0",
                        tool="search",
                        arguments={"q": "x"},
                        timestamp=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
                    ),
                    response=ToolResponse(
                        call_id="c0",
                        content={"ok": True},
                        timestamp=datetime(2026, 1, 2, 3, 4, 6, tzinfo=UTC),
                    ),
                ),
            ),
        )
        path = tmp_path / "trace.jsonl"
        save_jsonl(trace, path)
        loaded = load_jsonl(path, trace_id="t")
        assert loaded.steps[0].call.timestamp == trace.steps[0].call.timestamp
        assert loaded.steps[0].response.timestamp is None, (
            "plain adapter should drop response.timestamp (documented asymmetry)"
        )


class TestLoad:
    def test_load_minimal(self, tmp_path: Path) -> None:
        path = tmp_path / "t.jsonl"
        path.write_text(
            json.dumps({"call_id": "c0", "tool": "search"}) + "\n",
            encoding="utf-8",
        )
        trace = load_jsonl(path)
        assert len(trace) == 1
        assert trace.steps[0].call.tool == "search"
        assert trace.steps[0].response.content is None

    def test_blank_lines_skipped(self, tmp_path: Path) -> None:
        path = tmp_path / "t.jsonl"
        path.write_text(
            json.dumps({"call_id": "c0", "tool": "search"}) + "\n"
            "\n" + json.dumps({"call_id": "c1", "tool": "shell"}) + "\n",
            encoding="utf-8",
        )
        trace = load_jsonl(path)
        assert len(trace) == 2

    def test_trace_metadata_attached(self, tmp_path: Path) -> None:
        path = tmp_path / "t.jsonl"
        path.write_text(
            json.dumps({"call_id": "c0", "tool": "x"}) + "\n",
            encoding="utf-8",
        )
        trace = load_jsonl(path, trace_id="run42", trace_metadata={"model": "qwen"})
        assert trace.trace_id == "run42"
        assert trace.metadata == {"model": "qwen"}


class TestLoadErrors:
    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(TraceParseError, match="Could not read"):
            load_jsonl(tmp_path / "nope.jsonl")

    def test_bad_json_raises_with_line_number(self, tmp_path: Path) -> None:
        path = tmp_path / "t.jsonl"
        path.write_text(
            json.dumps({"call_id": "c0", "tool": "x"}) + "\n" + "not-json\n",
            encoding="utf-8",
        )
        with pytest.raises(TraceParseError, match=":2:"):
            load_jsonl(path)

    def test_non_object_line_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "t.jsonl"
        path.write_text("[1,2,3]\n", encoding="utf-8")
        with pytest.raises(TraceParseError, match="expected JSON object"):
            load_jsonl(path)

    def test_missing_required_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "t.jsonl"
        path.write_text(json.dumps({"tool": "x"}) + "\n", encoding="utf-8")
        with pytest.raises(TraceParseError, match="missing required field"):
            load_jsonl(path)

    def test_unknown_field_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "t.jsonl"
        path.write_text(
            json.dumps({"call_id": "c0", "tool": "x", "typo": 1}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(TraceParseError, match="unknown field"):
            load_jsonl(path)

    def test_bad_timestamp_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "t.jsonl"
        path.write_text(
            json.dumps({"call_id": "c0", "tool": "x", "timestamp": "not-a-date"}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(TraceParseError, match="unparseable timestamp"):
            load_jsonl(path)

    def test_deeply_nested_json_reports_as_parse_error(self, tmp_path: Path) -> None:
        # Deeply-nested JSON blows past some recursion limit on the way
        # in. Which limit depends on the host: Windows CPython 3.12
        # (small default stack) hits `json.loads`'s recursion first;
        # Linux/macOS (larger stack) often parse the JSON fine and hit
        # pydantic's `recursion_depth_exceeded` during model validation.
        # Both paths must wrap as `TraceParseError` — callers with
        # `except TraceParseError:` should not see a raw RecursionError.
        depth = 5000
        payload = "[" * depth + "1" + "]" * depth
        bad_line = '{"call_id": "c0", "tool": "x", "response_content": ' + payload + "}"
        path = tmp_path / "deep.jsonl"
        path.write_text(bad_line + "\n", encoding="utf-8")
        with pytest.raises(
            TraceParseError,
            match=r"nested too deep|invalid JSON|recursion_depth_exceeded|maximum validation depth",
        ):
            load_jsonl(path)

    def test_non_string_timestamp_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "t.jsonl"
        path.write_text(
            json.dumps({"call_id": "c0", "tool": "x", "timestamp": 1234567890}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(TraceParseError, match="ISO-8601 string"):
            load_jsonl(path)


class TestSave:
    def test_atomic_write_leaves_no_tmp_on_success(self, tmp_path: Path) -> None:
        trace = _trace_a()
        path = tmp_path / "t.jsonl"
        save_jsonl(trace, path)
        assert path.exists()
        assert not path.with_suffix(".jsonl.tmp").exists()

    def test_overwrites_existing(self, tmp_path: Path) -> None:
        path = tmp_path / "t.jsonl"
        path.write_text("stale\n", encoding="utf-8")
        save_jsonl(_trace_a(), path)
        # After overwrite, first line is a valid record (not 'stale')
        first = path.read_text(encoding="utf-8").splitlines()[0]
        assert json.loads(first)["call_id"] == "c0"
