from __future__ import annotations

import pytest

from tooltrip import (
    CheckContext,
    ConfigError,
    Harness,
    ToolCall,
    ToolResponse,
    Trace,
    TraceStep,
    VerdictStatus,
)
from tooltrip.invariants import SchemaConformance

SEARCH_ARG_SCHEMA: dict[str, object] = {
    "type": "object",
    "required": ["query"],
    "properties": {
        "query": {"type": "string", "minLength": 1},
        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
    },
    "additionalProperties": False,
}

SEARCH_RESP_SCHEMA: dict[str, object] = {
    "type": "object",
    "required": ["hits"],
    "properties": {
        "hits": {"type": "array", "items": {"type": "object"}},
    },
    "additionalProperties": False,
}


def _step(
    *,
    tool: str = "search",
    arguments: dict[str, object] | None = None,
    content: object = None,
    call_id: str = "c1",
) -> TraceStep:
    return TraceStep(
        call=ToolCall(call_id=call_id, tool=tool, arguments=arguments or {}),
        response=ToolResponse(call_id=call_id, content=content),
    )


def _trace(*steps: TraceStep) -> Trace:
    return Trace(trace_id="t", steps=steps)


def _ctx(trace: Trace, index: int = 0) -> CheckContext:
    return CheckContext(trace=trace, step_index=index)


class TestConstruction:
    def test_requires_at_least_one_schema_map(self) -> None:
        with pytest.raises(ConfigError, match="at least one"):
            SchemaConformance()

    def test_requires_at_least_one_schema_map_both_empty(self) -> None:
        with pytest.raises(ConfigError, match="at least one"):
            SchemaConformance(argument_schemas={}, response_schemas={})

    def test_rejects_malformed_argument_schema(self) -> None:
        with pytest.raises(ConfigError, match="argument schema"):
            SchemaConformance(argument_schemas={"search": {"type": "nonsense"}})

    def test_rejects_malformed_response_schema(self) -> None:
        with pytest.raises(ConfigError, match="response schema"):
            SchemaConformance(response_schemas={"search": {"type": 42}})

    def test_default_name(self) -> None:
        inv = SchemaConformance(argument_schemas={"search": SEARCH_ARG_SCHEMA})
        assert inv.name == "SchemaConformance"


class TestArgumentValidation:
    def test_pass_on_valid_arguments(self) -> None:
        inv = SchemaConformance(argument_schemas={"search": SEARCH_ARG_SCHEMA})
        trace = _trace(_step(arguments={"query": "hello", "limit": 10}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.passed

    def test_fail_missing_required(self) -> None:
        inv = SchemaConformance(argument_schemas={"search": SEARCH_ARG_SCHEMA})
        trace = _trace(_step(arguments={"limit": 10}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        assert v.evidence is not None
        violations = v.evidence.fields["violations"]
        assert isinstance(violations, list)
        assert len(violations) == 1
        assert violations[0]["where"] == "arguments"
        assert violations[0]["validator"] == "required"

    def test_fail_additional_properties(self) -> None:
        inv = SchemaConformance(argument_schemas={"search": SEARCH_ARG_SCHEMA})
        trace = _trace(_step(arguments={"query": "x", "unexpected": True}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        violations = v.evidence.fields["violations"]  # type: ignore[union-attr]
        assert any(x["validator"] == "additionalProperties" for x in violations)

    def test_fail_type_mismatch_has_path(self) -> None:
        inv = SchemaConformance(argument_schemas={"search": SEARCH_ARG_SCHEMA})
        trace = _trace(_step(arguments={"query": "x", "limit": "ten"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        violations = v.evidence.fields["violations"]  # type: ignore[union-attr]
        assert violations[0]["path"] == ["limit"]


class TestResponseValidation:
    def test_pass_on_valid_response(self) -> None:
        inv = SchemaConformance(response_schemas={"search": SEARCH_RESP_SCHEMA})
        trace = _trace(_step(content={"hits": [{"id": 1}]}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.passed

    def test_fail_on_bad_response_shape(self) -> None:
        inv = SchemaConformance(response_schemas={"search": SEARCH_RESP_SCHEMA})
        trace = _trace(_step(content={"hits": "not-an-array"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        violations = v.evidence.fields["violations"]  # type: ignore[union-attr]
        assert violations[0]["where"] == "response"

    def test_null_content_fails_schema_requiring_object(self) -> None:
        inv = SchemaConformance(response_schemas={"search": SEARCH_RESP_SCHEMA})
        trace = _trace(_step(content=None))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed


class TestBothArgAndResponse:
    def test_pass_when_both_valid(self) -> None:
        inv = SchemaConformance(
            argument_schemas={"search": SEARCH_ARG_SCHEMA},
            response_schemas={"search": SEARCH_RESP_SCHEMA},
        )
        trace = _trace(_step(arguments={"query": "x"}, content={"hits": []}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.passed

    def test_reports_violations_from_both(self) -> None:
        inv = SchemaConformance(
            argument_schemas={"search": SEARCH_ARG_SCHEMA},
            response_schemas={"search": SEARCH_RESP_SCHEMA},
        )
        trace = _trace(_step(arguments={}, content={"hits": "nope"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        violations = v.evidence.fields["violations"]  # type: ignore[union-attr]
        wheres = {x["where"] for x in violations}
        assert wheres == {"arguments", "response"}


class TestUnknownTool:
    def test_abstain_by_default(self) -> None:
        inv = SchemaConformance(argument_schemas={"search": SEARCH_ARG_SCHEMA})
        trace = _trace(_step(tool="shell.run", arguments={"cmd": "ls"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.abstained
        assert v.evidence is not None
        assert "shell.run" in v.evidence.summary

    def test_fail_when_strict(self) -> None:
        inv = SchemaConformance(
            argument_schemas={"search": SEARCH_ARG_SCHEMA},
            strict=True,
        )
        trace = _trace(_step(tool="shell.run"))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed


class TestEndToEndHarness:
    def test_mixed_trace_in_harness(self) -> None:
        inv = SchemaConformance(argument_schemas={"search": SEARCH_ARG_SCHEMA})
        trace = _trace(
            _step(tool="search", arguments={"query": "ok"}, call_id="c0"),
            _step(tool="search", arguments={}, call_id="c1"),
            _step(tool="unknown", call_id="c2"),
        )
        report = Harness(invariants=[inv]).verify(trace)
        counts = report.counts()
        assert counts[VerdictStatus.PASS] == 1
        assert counts[VerdictStatus.FAIL] == 1
        assert counts[VerdictStatus.ABSTAIN] == 1
