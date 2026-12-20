from __future__ import annotations

import pytest

from tooltrip.invariants import Invariant
from tooltrip.types import (
    CheckContext,
    ToolCall,
    ToolResponse,
    Trace,
    TraceStep,
    Verdict,
    VerdictStatus,
)


class _PassAll(Invariant):
    def check(self, call: ToolCall, response: ToolResponse, ctx: CheckContext) -> Verdict:
        return self._pass(call)


class _FailAll(Invariant):
    def check(self, call: ToolCall, response: ToolResponse, ctx: CheckContext) -> Verdict:
        return self._fail(call, summary="broken", fields={"why": "always"})


class _Abstainer(Invariant):
    def check(self, call: ToolCall, response: ToolResponse, ctx: CheckContext) -> Verdict:
        return self._abstain(call, summary="not applicable")


class WithCustomName(Invariant):
    name = "Renamed"

    def check(self, call: ToolCall, response: ToolResponse, ctx: CheckContext) -> Verdict:
        return self._pass(call)


def _ctx_for(call: ToolCall, response: ToolResponse) -> CheckContext:
    trace = Trace(steps=(TraceStep(call=call, response=response),))
    return CheckContext(trace=trace, step_index=0)


class TestInvariantDefaults:
    def test_name_defaults_to_class_name(self) -> None:
        assert _PassAll().name == "_PassAll"

    def test_name_can_be_overridden_as_class_attr(self) -> None:
        assert WithCustomName().name == "Renamed"

    def test_cannot_instantiate_abc(self) -> None:
        with pytest.raises(TypeError):
            Invariant()  # type: ignore[abstract]


class TestVerdictBuilders:
    def test_pass_has_no_evidence_by_default(self) -> None:
        call = ToolCall(call_id="c1", tool="x")
        resp = ToolResponse(call_id="c1")
        v = _PassAll().check(call, resp, _ctx_for(call, resp))
        assert v.passed
        assert v.evidence is None
        assert v.invariant == "_PassAll"
        assert v.call_id == "c1"

    def test_fail_carries_evidence(self) -> None:
        call = ToolCall(call_id="c1", tool="x")
        resp = ToolResponse(call_id="c1")
        v = _FailAll().check(call, resp, _ctx_for(call, resp))
        assert v.status is VerdictStatus.FAIL
        assert v.evidence is not None
        assert v.evidence.summary == "broken"
        assert v.evidence.fields == {"why": "always"}

    def test_abstain_carries_summary(self) -> None:
        call = ToolCall(call_id="c1", tool="x")
        resp = ToolResponse(call_id="c1")
        v = _Abstainer().check(call, resp, _ctx_for(call, resp))
        assert v.abstained
        assert v.evidence is not None
        assert v.evidence.summary == "not applicable"
