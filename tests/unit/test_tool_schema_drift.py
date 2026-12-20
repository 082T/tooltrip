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
from tooltrip.invariants import ToolSchemaDrift


def _step(call_id: str, tool: str, args: dict[str, object]) -> TraceStep:
    return TraceStep(
        call=ToolCall(call_id=call_id, tool=tool, arguments=args),
        response=ToolResponse(call_id=call_id),
    )


class TestConstruction:
    def test_bad_anchor_rejected(self) -> None:
        with pytest.raises(ConfigError, match=r"anchor"):
            ToolSchemaDrift(anchor="middle")


class TestBehavior:
    def test_first_call_abstains(self) -> None:
        inv = ToolSchemaDrift()
        trace = Trace(steps=(_step("c0", "search", {"query": "x"}),))
        report = Harness(invariants=[inv]).verify(trace)
        assert report.counts()[VerdictStatus.ABSTAIN] == 1

    def test_identical_shape_passes(self) -> None:
        inv = ToolSchemaDrift()
        trace = Trace(
            steps=(
                _step("c0", "search", {"query": "x"}),
                _step("c1", "search", {"query": "y"}),
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        counts = report.counts()
        assert counts[VerdictStatus.ABSTAIN] == 1
        assert counts[VerdictStatus.PASS] == 1

    def test_added_key_flagged(self) -> None:
        inv = ToolSchemaDrift()
        trace = Trace(
            steps=(
                _step("c0", "search", {"query": "x"}),
                _step("c1", "search", {"query": "y", "extra": 1}),
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        failures = report.failures()
        assert len(failures) == 1
        assert failures[0].evidence.fields["added"] == ["extra"]  # type: ignore[union-attr]
        assert failures[0].evidence.fields["anchor_call_id"] == "c0"  # type: ignore[union-attr]

    def test_removed_key_flagged(self) -> None:
        inv = ToolSchemaDrift()
        trace = Trace(
            steps=(
                _step("c0", "search", {"query": "x", "limit": 10}),
                _step("c1", "search", {"query": "y"}),
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        failures = report.failures()
        assert failures[0].evidence.fields["removed"] == ["limit"]  # type: ignore[union-attr]

    def test_different_tools_not_compared(self) -> None:
        inv = ToolSchemaDrift()
        trace = Trace(
            steps=(
                _step("c0", "search", {"query": "x"}),
                _step("c1", "shell", {"cmd": "ls"}),
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        # Both tools get ABSTAIN (each is a first-observation)
        assert report.counts()[VerdictStatus.ABSTAIN] == 2


class TestAnchors:
    def test_first_anchor_stays_with_first_call(self) -> None:
        # c0 and c2 identical; c1 drifted. first-anchor → c2 compared to c0 → PASS.
        inv = ToolSchemaDrift(anchor="first")
        trace = Trace(
            steps=(
                _step("c0", "search", {"query": "x"}),
                _step("c1", "search", {"query": "y", "evil": 1}),
                _step("c2", "search", {"query": "z"}),
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        counts = report.counts()
        assert counts[VerdictStatus.ABSTAIN] == 1  # c0
        assert counts[VerdictStatus.FAIL] == 1  # c1
        assert counts[VerdictStatus.PASS] == 1  # c2

    def test_largest_anchor_promotes_widest_shape(self) -> None:
        # c0: {query}, c1: {query, evil}, c2: {query}.
        # largest-anchor: at c2's step, c1 is the largest prior → compare {query} vs {query, evil}.
        inv = ToolSchemaDrift(anchor="largest")
        trace = Trace(
            steps=(
                _step("c0", "search", {"query": "x"}),
                _step("c1", "search", {"query": "y", "evil": 1}),
                _step("c2", "search", {"query": "z"}),
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        failures = report.failures()
        # c1 fails (vs c0's smaller anchor), c2 fails (vs c1's largest anchor)
        assert len(failures) == 2


class TestToolFilter:
    def test_only_declared_tools_checked(self) -> None:
        inv = ToolSchemaDrift(tools={"search"})
        trace = Trace(
            steps=(
                _step("c0", "shell", {"cmd": "a"}),
                _step("c1", "shell", {"cmd": "b", "extra": 1}),  # drift, but not checked
                _step("c2", "search", {"query": "x"}),
                _step("c3", "search", {"query": "y", "extra": 1}),  # drift in checked set
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        failures = report.failures()
        assert len(failures) == 1
        assert failures[0].call_id == "c3"


class TestDirectCheckFallbackPath:
    """`check()` outside a Harness (no `prepare`) falls back to the linear scan."""

    def test_direct_check_without_prepare_still_detects_drift(self) -> None:
        inv = ToolSchemaDrift(anchor="first")
        trace = Trace(
            steps=(
                _step("c0", "search", {"query": "x"}),
                _step("c1", "search", {"query": "y", "extra": 1}),
            )
        )
        ctx = CheckContext(trace=trace, step_index=1)
        verdict = inv.check(trace.steps[1].call, trace.steps[1].response, ctx)
        assert verdict.failed

    def test_largest_anchor_direct_check(self) -> None:
        inv = ToolSchemaDrift(anchor="largest")
        trace = Trace(
            steps=(
                _step("c0", "search", {"a": 1}),
                _step("c1", "search", {"a": 1, "b": 2}),  # larger — anchor now
                _step("c2", "search", {"a": 1}),  # drift vs c1 anchor
            )
        )
        ctx = CheckContext(trace=trace, step_index=2)
        verdict = inv.check(trace.steps[2].call, trace.steps[2].response, ctx)
        assert verdict.failed

    def test_prepare_populates_index_then_reset_clears(self) -> None:
        inv = ToolSchemaDrift(anchor="first")
        trace = Trace(
            steps=(
                _step("c0", "search", {"query": "x"}),
                _step("c1", "search", {"query": "y"}),
            )
        )
        inv.prepare(trace)
        # Keyed by step_index, not call_id.
        assert 0 in inv._anchor_by_step_index  # type: ignore[attr-defined]
        assert 1 in inv._anchor_by_step_index  # type: ignore[attr-defined]
        inv.reset()
        assert inv._anchor_by_step_index == {}  # type: ignore[attr-defined]

    def test_duplicate_call_ids_do_not_corrupt_verdicts(self) -> None:
        # Regression: an earlier prepare-index design keyed on call_id;
        # two steps sharing a call_id flipped the earlier step's verdict.
        inv = ToolSchemaDrift(anchor="first")
        trace = Trace(
            steps=(
                _step("dup", "search", {"query": "x"}),  # ABSTAIN (first)
                _step("dup", "search", {"query": "y"}),  # PASS (same keys)
                _step("dup", "search", {"query": "z", "extra": 1}),  # FAIL (drift)
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        statuses = [v.status for v in report.verdicts]
        assert statuses == [VerdictStatus.ABSTAIN, VerdictStatus.PASS, VerdictStatus.FAIL]
