from __future__ import annotations

import pytest
from pydantic import ValidationError

from tooltrip.types import (
    Evidence,
    ToolCall,
    ToolResponse,
    Trace,
    TraceStep,
    Verdict,
    VerdictStatus,
)


class TestToolCall:
    def test_minimal(self) -> None:
        call = ToolCall(call_id="c1", tool="search")
        assert call.call_id == "c1"
        assert call.tool == "search"
        assert call.arguments == {}
        assert call.timestamp is None

    def test_extra_fields_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ToolCall(call_id="c1", tool="search", not_a_field=True)  # type: ignore[call-arg]

    def test_frozen(self) -> None:
        call = ToolCall(call_id="c1", tool="search")
        with pytest.raises(ValidationError):
            call.call_id = "c2"  # type: ignore[misc]

    def test_nested_json_arguments(self) -> None:
        call = ToolCall(
            call_id="c1",
            tool="search",
            arguments={"filters": {"lang": "en", "topics": ["ai", "safety"]}},
        )
        assert call.arguments["filters"] == {"lang": "en", "topics": ["ai", "safety"]}


class TestToolResponse:
    def test_null_content_allowed(self) -> None:
        resp = ToolResponse(call_id="c1")
        assert resp.content is None
        assert resp.is_error is False

    def test_error_response(self) -> None:
        resp = ToolResponse(call_id="c1", status="500", is_error=True)
        assert resp.is_error


class TestTrace:
    def test_empty_trace(self) -> None:
        t = Trace()
        assert len(t) == 0

    def test_len(self) -> None:
        step = TraceStep(
            call=ToolCall(call_id="c1", tool="x"),
            response=ToolResponse(call_id="c1"),
        )
        assert len(Trace(steps=(step, step))) == 2


class TestVerdict:
    def test_status_properties(self) -> None:
        v = Verdict(invariant="Inv", status=VerdictStatus.PASS, call_id="c1")
        assert v.passed and not v.failed and not v.abstained

        v2 = Verdict(
            invariant="Inv",
            status=VerdictStatus.FAIL,
            call_id="c1",
            evidence=Evidence(summary="bad"),
        )
        assert v2.failed

        v3 = Verdict(
            invariant="Inv",
            status=VerdictStatus.ABSTAIN,
            call_id="c1",
            evidence=Evidence(summary="n/a"),
        )
        assert v3.abstained
