from __future__ import annotations

import pytest

from tooltrip import (
    ConfigError,
    Harness,
    ToolCall,
    ToolResponse,
    Trace,
    TraceStep,
)
from tooltrip.enforcement import (
    ABSTAIN_SENTINEL_KEY,
    ABSTAIN_STATUS,
    is_abstain_response,
    replace_faulted_responses,
)
from tooltrip.invariants import SchemaConformance


def _trace(trace_id: str | None = "t") -> Trace:
    return Trace(
        trace_id=trace_id,
        steps=(
            TraceStep(
                call=ToolCall(call_id="c0", tool="search", arguments={"query": "ok"}),
                response=ToolResponse(call_id="c0", content={"hits": []}),
            ),
            TraceStep(
                call=ToolCall(call_id="c1", tool="search", arguments={}),
                response=ToolResponse(call_id="c1", content={"hits": []}),
            ),
        ),
    )


def _schema_inv() -> SchemaConformance:
    return SchemaConformance(
        argument_schemas={
            "search": {"type": "object", "required": ["query"]},
        }
    )


class TestReplacement:
    def test_no_failures_returns_input_unchanged(self) -> None:
        inv = SchemaConformance(argument_schemas={"other": {"type": "object"}})
        trace = _trace()
        report = Harness(invariants=[inv]).verify(trace)
        enforced = replace_faulted_responses(trace, report)
        assert enforced == trace

    def test_no_failures_still_returns_fresh_trace(self) -> None:
        # On the all-pass path, enforced must NOT be the input `trace` object
        # (aliasing would let callers mutate the input's metadata dict
        # through the returned handle, defeating the frozen contract).
        inv = SchemaConformance(argument_schemas={"other": {"type": "object"}})
        trace = Trace(
            steps=_trace().steps,
            metadata={"origin": "test"},
        )
        report = Harness(invariants=[inv]).verify(trace)
        enforced = replace_faulted_responses(trace, report)
        assert enforced is not trace
        assert enforced.metadata is not trace.metadata

    def test_faulted_step_is_replaced(self) -> None:
        trace = _trace()
        report = Harness(invariants=[_schema_inv()]).verify(trace)
        enforced = replace_faulted_responses(trace, report)

        # c0 passed, c1 failed → c0 unchanged, c1 rewritten
        assert enforced.steps[0] == trace.steps[0]
        assert enforced.steps[1].response.status == ABSTAIN_STATUS
        assert enforced.steps[1].response.is_error is True

    def test_trace_length_preserved(self) -> None:
        trace = _trace()
        report = Harness(invariants=[_schema_inv()]).verify(trace)
        enforced = replace_faulted_responses(trace, report)
        assert len(enforced) == len(trace)

    def test_call_identity_preserved(self) -> None:
        trace = _trace()
        report = Harness(invariants=[_schema_inv()]).verify(trace)
        enforced = replace_faulted_responses(trace, report)
        # Call payload (id, tool, args) is unchanged on the rewritten step.
        assert enforced.steps[1].call == trace.steps[1].call

    def test_agent_text_preserved(self) -> None:
        trace = Trace(
            steps=(
                TraceStep(
                    call=ToolCall(call_id="c1", tool="search", arguments={}),
                    response=ToolResponse(call_id="c1"),
                    agent_text_after="original follow-up",
                ),
            ),
        )
        report = Harness(invariants=[_schema_inv()]).verify(trace)
        enforced = replace_faulted_responses(trace, report)
        assert enforced.steps[0].agent_text_after == "original follow-up"


class TestSentinelContent:
    def test_content_shape(self) -> None:
        trace = _trace()
        report = Harness(invariants=[_schema_inv()]).verify(trace)
        enforced = replace_faulted_responses(trace, report)
        content = enforced.steps[1].response.content
        assert isinstance(content, dict)
        assert content[ABSTAIN_SENTINEL_KEY] is True
        assert "failed_invariants" in content
        assert content["failed_invariants"] == ["SchemaConformance"]
        assert "reasons" in content

    def test_extra_fields_merged(self) -> None:
        trace = _trace()
        report = Harness(invariants=[_schema_inv()]).verify(trace)
        enforced = replace_faulted_responses(
            trace, report, extra_fields={"policy": "v1", "replay_id": "r42"}
        )
        content = enforced.steps[1].response.content
        assert isinstance(content, dict)
        assert content["policy"] == "v1"
        assert content["replay_id"] == "r42"


class TestIsAbstainResponse:
    def test_detects_rewritten_response(self) -> None:
        trace = _trace()
        report = Harness(invariants=[_schema_inv()]).verify(trace)
        enforced = replace_faulted_responses(trace, report)
        assert is_abstain_response(enforced.steps[1].response)

    def test_false_on_original_response(self) -> None:
        trace = _trace()
        assert not is_abstain_response(trace.steps[0].response)

    def test_false_on_non_dict_content(self) -> None:
        resp = ToolResponse(call_id="x", content="just a string")
        assert not is_abstain_response(resp)

    def test_false_on_dict_without_sentinel(self) -> None:
        resp = ToolResponse(call_id="x", content={"something": "else"})
        assert not is_abstain_response(resp)


class TestTraceIdCheck:
    def test_mismatch_raises(self) -> None:
        trace = _trace(trace_id="a")
        report = Harness(invariants=[_schema_inv()]).verify(trace)
        # Construct a different-id trace to pass in by surgery
        trace_b = Trace(trace_id="b", steps=trace.steps)
        with pytest.raises(ConfigError, match="trace_id mismatch"):
            replace_faulted_responses(trace_b, report)

    def test_both_none_is_allowed(self) -> None:
        trace = _trace(trace_id=None)
        report = Harness(invariants=[_schema_inv()]).verify(trace)
        # trace.trace_id is None, report.trace_id is None → no check runs
        enforced = replace_faulted_responses(trace, report)
        assert enforced.trace_id is None


class TestReChecking:
    def test_rechecked_trace_still_fails_the_argument_check(self) -> None:
        """Replaced response satisfies response-level checks but call-level
        invariants still see the original argument violation."""
        trace = _trace()
        inv = _schema_inv()
        report = Harness(invariants=[inv]).verify(trace)
        enforced = replace_faulted_responses(trace, report)
        # The argument is still missing, so re-checking still fails.
        re_report = Harness(invariants=[inv]).verify(enforced)
        assert len(re_report.failures()) == 1
