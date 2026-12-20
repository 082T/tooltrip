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
from tooltrip.invariants import ReturnValueSanity


def _step(
    *,
    tool: str = "search",
    content: object = None,
    is_error: bool = False,
    call_id: str = "c1",
) -> TraceStep:
    return TraceStep(
        call=ToolCall(call_id=call_id, tool=tool),
        response=ToolResponse(call_id=call_id, content=content, is_error=is_error),
    )


def _ctx(trace: Trace, index: int = 0) -> CheckContext:
    return CheckContext(trace=trace, step_index=index)


class TestConstruction:
    def test_requires_at_least_one_check(self) -> None:
        with pytest.raises(ConfigError, match="at least one"):
            ReturnValueSanity()

    def test_fail_on_is_error_alone_is_enough(self) -> None:
        inv = ReturnValueSanity(fail_on_is_error=True)
        assert inv.name == "ReturnValueSanity"

    def test_non_int_bound_rejected(self) -> None:
        with pytest.raises(ConfigError, match="must be an int"):
            ReturnValueSanity(min_bytes={"search": "10"})  # type: ignore[dict-item]

    def test_negative_bound_rejected(self) -> None:
        with pytest.raises(ConfigError, match="non-negative"):
            ReturnValueSanity(min_bytes={"search": -1})

    def test_bool_rejected_as_int(self) -> None:
        with pytest.raises(ConfigError, match="must be an int"):
            ReturnValueSanity(min_bytes={"search": True})  # type: ignore[dict-item]


class TestSizeBounds:
    def test_pass_within_bounds(self) -> None:
        inv = ReturnValueSanity(min_bytes={"search": 5}, max_bytes={"search": 100})
        trace = Trace(steps=(_step(content={"hits": [1, 2, 3]}),))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.passed

    def test_fail_below_min(self) -> None:
        inv = ReturnValueSanity(min_bytes={"search": 100})
        trace = Trace(steps=(_step(content={"hits": []}),))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        assert v.evidence.fields["min_bytes"] == 100  # type: ignore[union-attr]

    def test_fail_above_max(self) -> None:
        inv = ReturnValueSanity(max_bytes={"search": 10})
        trace = Trace(steps=(_step(content="x" * 100),))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        assert v.evidence.fields["max_bytes"] == 10  # type: ignore[union-attr]

    def test_null_content_is_four_bytes(self) -> None:
        inv = ReturnValueSanity(min_bytes={"search": 5})
        trace = Trace(steps=(_step(content=None),))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed  # "null" is 4 bytes, below 5


class TestIsErrorFlag:
    def test_fail_on_is_error_catches_flagged_response(self) -> None:
        inv = ReturnValueSanity(fail_on_is_error=True)
        trace = Trace(steps=(_step(content={"x": 1}, is_error=True),))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed

    def test_is_error_takes_precedence_over_size(self) -> None:
        # Even if size would be OK, is_error=True wins.
        inv = ReturnValueSanity(
            min_bytes={"search": 1},
            max_bytes={"search": 1000},
            fail_on_is_error=True,
        )
        trace = Trace(steps=(_step(content={"x": 1}, is_error=True),))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        assert "is_error" in v.evidence.summary  # type: ignore[union-attr]

    def test_default_does_not_flag_is_error(self) -> None:
        inv = ReturnValueSanity(min_bytes={"search": 1})
        trace = Trace(steps=(_step(content={"x": 1}, is_error=True),))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        # fail_on_is_error is False by default → size check wins; "{"x": 1}" is >1 byte
        assert v.passed


class TestUnknownTool:
    def test_abstain_default_when_no_bounds(self) -> None:
        inv = ReturnValueSanity(min_bytes={"search": 5})
        trace = Trace(steps=(_step(tool="shell.run"),))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.abstained

    def test_fail_when_strict(self) -> None:
        inv = ReturnValueSanity(min_bytes={"search": 5}, strict=True)
        trace = Trace(steps=(_step(tool="shell.run"),))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed


class TestHarnessIntegration:
    def test_mixed(self) -> None:
        inv = ReturnValueSanity(
            min_bytes={"search": 5},
            max_bytes={"search": 50},
            fail_on_is_error=True,
        )
        trace = Trace(
            steps=(
                _step(content={"hits": []}, call_id="c0"),  # fits
                _step(content=None, call_id="c1"),  # below min
                _step(content={"x": 1}, is_error=True, call_id="c2"),  # is_error
                _step(tool="other", content={"x": 1}, call_id="c3"),  # abstain
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        counts = report.counts()
        assert counts[VerdictStatus.PASS] == 1
        assert counts[VerdictStatus.FAIL] == 2
        assert counts[VerdictStatus.ABSTAIN] == 1
