from __future__ import annotations

import json
from pathlib import Path

import pytest

from tooltrip.adapters.otel import load_otel
from tooltrip.exceptions import TraceParseError


def _make_tool_span(
    *,
    span_id: str,
    tool: str,
    arguments: dict[str, object],
    response_content: object,
    start_time_nanos: int,
    status: str | None = "ok",
    is_error: bool = False,
    trace_id: str = "abcdef",
) -> dict[str, object]:
    attrs: list[dict[str, object]] = [
        {"key": "gen_ai.tool.name", "value": {"stringValue": tool}},
        {"key": "gen_ai.tool.arguments", "value": {"stringValue": json.dumps(arguments)}},
        {
            "key": "gen_ai.tool.response",
            "value": {"stringValue": json.dumps(response_content)},
        },
    ]
    if status is not None:
        attrs.append({"key": "gen_ai.tool.status", "value": {"stringValue": status}})
    if is_error:
        attrs.append({"key": "gen_ai.tool.is_error", "value": {"boolValue": True}})
    return {
        "traceId": trace_id,
        "spanId": span_id,
        "name": "tool.invoke",
        "startTimeUnixNano": str(start_time_nanos),
        "attributes": attrs,
    }


def _wrap(spans: list[dict[str, object]]) -> dict[str, object]:
    return {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {"spans": spans},
                ],
            },
        ],
    }


class TestLoad:
    def test_load_single_tool_span(self, tmp_path: Path) -> None:
        doc = _wrap(
            [
                _make_tool_span(
                    span_id="s1",
                    tool="search",
                    arguments={"query": "foo"},
                    response_content={"hits": [1]},
                    start_time_nanos=1000,
                ),
            ]
        )
        p = tmp_path / "otel.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        trace = load_otel(p)
        assert len(trace) == 1
        step = trace.steps[0]
        assert step.call.tool == "search"
        assert step.call.arguments == {"query": "foo"}
        assert step.response.content == {"hits": [1]}
        assert step.response.status == "ok"
        assert step.response.is_error is False

    def test_sorts_by_start_time(self, tmp_path: Path) -> None:
        # Spans appear in the file in order c, a, b with nanos 300, 100, 200.
        doc = _wrap(
            [
                _make_tool_span(
                    span_id="c",
                    tool="search",
                    arguments={"query": "c"},
                    response_content={},
                    start_time_nanos=300,
                ),
                _make_tool_span(
                    span_id="a",
                    tool="search",
                    arguments={"query": "a"},
                    response_content={},
                    start_time_nanos=100,
                ),
                _make_tool_span(
                    span_id="b",
                    tool="search",
                    arguments={"query": "b"},
                    response_content={},
                    start_time_nanos=200,
                ),
            ]
        )
        p = tmp_path / "otel.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        trace = load_otel(p)
        assert [s.call.call_id for s in trace.steps] == ["a", "b", "c"]

    def test_is_error_bool(self, tmp_path: Path) -> None:
        doc = _wrap(
            [
                _make_tool_span(
                    span_id="s1",
                    tool="search",
                    arguments={},
                    response_content=None,
                    start_time_nanos=100,
                    is_error=True,
                    status="error",
                ),
            ]
        )
        p = tmp_path / "otel.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        trace = load_otel(p)
        assert trace.steps[0].response.is_error is True
        assert trace.steps[0].response.status == "error"

    def test_non_tool_spans_skipped(self, tmp_path: Path) -> None:
        doc = _wrap(
            [
                {
                    "traceId": "t",
                    "spanId": "nontool",
                    "name": "http.request",
                    "startTimeUnixNano": "0",
                    "attributes": [{"key": "http.url", "value": {"stringValue": "/x"}}],
                },
                _make_tool_span(
                    span_id="s1",
                    tool="search",
                    arguments={},
                    response_content={},
                    start_time_nanos=100,
                ),
            ]
        )
        p = tmp_path / "otel.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        trace = load_otel(p)
        assert len(trace) == 1
        assert trace.steps[0].call.call_id == "s1"

    def test_trace_id_inherited_from_first_tool_span(self, tmp_path: Path) -> None:
        doc = _wrap(
            [
                _make_tool_span(
                    span_id="s1",
                    tool="search",
                    arguments={},
                    response_content={},
                    start_time_nanos=100,
                    trace_id="inherit-me",
                ),
            ]
        )
        p = tmp_path / "otel.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        assert load_otel(p).trace_id == "inherit-me"

    def test_explicit_trace_id_wins(self, tmp_path: Path) -> None:
        doc = _wrap(
            [
                _make_tool_span(
                    span_id="s1",
                    tool="search",
                    arguments={},
                    response_content={},
                    start_time_nanos=100,
                    trace_id="from-otel",
                ),
            ]
        )
        p = tmp_path / "otel.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        assert load_otel(p, trace_id="override").trace_id == "override"

    def test_list_of_traces_at_root_accepted(self, tmp_path: Path) -> None:
        doc = [
            _wrap(
                [
                    _make_tool_span(
                        span_id="s1",
                        tool="search",
                        arguments={},
                        response_content={},
                        start_time_nanos=100,
                    ),
                ]
            ),
            _wrap(
                [
                    _make_tool_span(
                        span_id="s2",
                        tool="search",
                        arguments={},
                        response_content={},
                        start_time_nanos=200,
                    ),
                ]
            ),
        ]
        p = tmp_path / "otel.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        trace = load_otel(p)
        assert len(trace) == 2


class TestLoadErrors:
    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(TraceParseError, match="Could not read"):
            load_otel(tmp_path / "nope.json")

    def test_invalid_json(self, tmp_path: Path) -> None:
        p = tmp_path / "otel.json"
        p.write_text("{ not json", encoding="utf-8")
        with pytest.raises(TraceParseError, match="invalid JSON"):
            load_otel(p)

    def test_non_dict_root(self, tmp_path: Path) -> None:
        p = tmp_path / "otel.json"
        p.write_text("42", encoding="utf-8")
        with pytest.raises(TraceParseError, match="dict or list"):
            load_otel(p)

    def test_tool_span_missing_arguments_object_raises(self, tmp_path: Path) -> None:
        span: dict[str, object] = {
            "traceId": "t",
            "spanId": "s1",
            "name": "tool",
            "startTimeUnixNano": "0",
            "attributes": [
                {"key": "gen_ai.tool.name", "value": {"stringValue": "search"}},
                {"key": "gen_ai.tool.arguments", "value": {"stringValue": "not-an-object"}},
            ],
        }
        p = tmp_path / "otel.json"
        p.write_text(json.dumps(_wrap([span])), encoding="utf-8")
        with pytest.raises(TraceParseError, match="JSON object"):
            load_otel(p)

    def test_tool_span_missing_span_id(self, tmp_path: Path) -> None:
        span: dict[str, object] = {
            "traceId": "t",
            "name": "tool",
            "startTimeUnixNano": "0",
            "attributes": [{"key": "gen_ai.tool.name", "value": {"stringValue": "search"}}],
        }
        p = tmp_path / "otel.json"
        p.write_text(json.dumps(_wrap([span])), encoding="utf-8")
        with pytest.raises(TraceParseError, match="missing `spanId`"):
            load_otel(p)


class TestHostileJSONAttribute:
    def test_deeply_nested_json_in_attribute_does_not_crash(self, tmp_path: Path) -> None:
        # json.loads raises RecursionError on sufficiently deep nesting
        # under CPython's default recursion limit. OTEL embeds JSON inside
        # a `stringValue`; a hostile export must not be able to kill the
        # harness. The adapter should pass the raw string through on
        # RecursionError.
        depth = 20000
        deep_json = "[" * depth + "1" + "]" * depth
        span = _make_tool_span(
            span_id="c0",
            tool="search",
            arguments={"q": "x"},
            response_content={"ok": True},
            start_time_nanos=0,
        )
        # Overwrite the response attribute with the pathological payload.
        attrs = span["attributes"]
        assert isinstance(attrs, list)
        for attr in attrs:
            assert isinstance(attr, dict)
            if attr["key"] == "gen_ai.tool.response":
                attr["value"] = {"stringValue": deep_json}
        p = tmp_path / "otel.json"
        p.write_text(json.dumps(_wrap([span])), encoding="utf-8")
        trace = load_otel(p)
        assert len(trace.steps) == 1
        # The response content is passed through as the raw string, not
        # decoded (would have blown the stack).
        assert trace.steps[0].response.content == deep_json
