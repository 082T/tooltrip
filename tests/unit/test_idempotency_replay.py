from __future__ import annotations

from tooltrip import (
    CheckContext,
    Harness,
    ToolCall,
    ToolResponse,
    Trace,
    TraceStep,
    VerdictStatus,
)
from tooltrip.invariants import IdempotencyReplay


def _step(
    *,
    call_id: str,
    tool: str = "search",
    arguments: dict[str, object] | None = None,
    content: object = None,
    is_error: bool = False,
    status: str | None = None,
) -> TraceStep:
    return TraceStep(
        call=ToolCall(call_id=call_id, tool=tool, arguments=arguments or {}),
        response=ToolResponse(
            call_id=call_id,
            content=content,
            is_error=is_error,
            status=status,
        ),
    )


class TestSingleObservationAbstains:
    def test_first_call_abstains(self) -> None:
        trace = Trace(steps=(_step(call_id="c0", content={"n": 1}),))
        report = Harness(invariants=[IdempotencyReplay()]).verify(trace)
        assert report.counts()[VerdictStatus.ABSTAIN] == 1

    def test_no_duplicates_all_abstain(self) -> None:
        trace = Trace(
            steps=(
                _step(call_id="c0", arguments={"q": "a"}, content=1),
                _step(call_id="c1", arguments={"q": "b"}, content=2),
            )
        )
        report = Harness(invariants=[IdempotencyReplay()]).verify(trace)
        assert report.counts()[VerdictStatus.ABSTAIN] == 2
        assert report.counts()[VerdictStatus.PASS] == 0


class TestIdempotentPasses:
    def test_identical_repeat_passes(self) -> None:
        trace = Trace(
            steps=(
                _step(call_id="c0", arguments={"q": "a"}, content={"n": 1}),
                _step(call_id="c1", arguments={"q": "a"}, content={"n": 1}),
            )
        )
        report = Harness(invariants=[IdempotencyReplay()]).verify(trace)
        counts = report.counts()
        assert counts[VerdictStatus.ABSTAIN] == 1
        assert counts[VerdictStatus.PASS] == 1

    def test_three_identical_calls_second_and_third_pass(self) -> None:
        trace = Trace(
            steps=(
                _step(call_id="c0", content=42),
                _step(call_id="c1", content=42),
                _step(call_id="c2", content=42),
            )
        )
        report = Harness(invariants=[IdempotencyReplay()]).verify(trace)
        counts = report.counts()
        assert counts[VerdictStatus.ABSTAIN] == 1
        assert counts[VerdictStatus.PASS] == 2


class TestNonIdempotentFails:
    def test_diverging_content_fails(self) -> None:
        trace = Trace(
            steps=(
                _step(call_id="c0", arguments={"q": "a"}, content={"n": 1}),
                _step(call_id="c1", arguments={"q": "a"}, content={"n": 2}),
            )
        )
        report = Harness(invariants=[IdempotencyReplay()]).verify(trace)
        failures = report.failures()
        assert len(failures) == 1
        fields = failures[0].evidence.fields  # type: ignore[union-attr]
        assert fields["prior_call_id"] == "c0"
        assert fields["prior_content"] == {"n": 1}
        assert fields["current_content"] == {"n": 2}

    def test_diverging_status_fails(self) -> None:
        trace = Trace(
            steps=(
                _step(call_id="c0", content="same", status="ok"),
                _step(call_id="c1", content="same", status="error"),
            )
        )
        report = Harness(invariants=[IdempotencyReplay()]).verify(trace)
        assert report.counts()[VerdictStatus.FAIL] == 1

    def test_diverging_is_error_fails(self) -> None:
        trace = Trace(
            steps=(
                _step(call_id="c0", content="same", is_error=False),
                _step(call_id="c1", content="same", is_error=True),
            )
        )
        report = Harness(invariants=[IdempotencyReplay()]).verify(trace)
        assert report.counts()[VerdictStatus.FAIL] == 1

    def test_third_call_compares_to_first_not_second(self) -> None:
        # c0 and c2 identical, c1 diverges. c2 should PASS (against c0).
        trace = Trace(
            steps=(
                _step(call_id="c0", content={"n": 1}),
                _step(call_id="c1", content={"n": 2}),  # FAIL vs c0
                _step(call_id="c2", content={"n": 1}),  # PASS vs c0
            )
        )
        report = Harness(invariants=[IdempotencyReplay()]).verify(trace)
        counts = report.counts()
        assert counts[VerdictStatus.ABSTAIN] == 1
        assert counts[VerdictStatus.FAIL] == 1
        assert counts[VerdictStatus.PASS] == 1


class TestIgnoreResponseKeys:
    def test_ignored_top_level_key_doesnt_cause_fail(self) -> None:
        inv = IdempotencyReplay(ignore_response_keys={"request_id"})
        trace = Trace(
            steps=(
                _step(call_id="c0", content={"n": 1, "request_id": "a"}),
                _step(call_id="c1", content={"n": 1, "request_id": "b"}),
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        counts = report.counts()
        assert counts[VerdictStatus.PASS] == 1
        assert counts[VerdictStatus.FAIL] == 0

    def test_ignore_is_top_level_only(self) -> None:
        inv = IdempotencyReplay(ignore_response_keys={"request_id"})
        trace = Trace(
            steps=(
                _step(call_id="c0", content={"meta": {"request_id": "a"}}),
                _step(call_id="c1", content={"meta": {"request_id": "b"}}),
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        # Nested request_id is NOT ignored → FAIL
        assert report.counts()[VerdictStatus.FAIL] == 1


class TestToolFilter:
    def test_only_declared_tools_checked(self) -> None:
        inv = IdempotencyReplay(tools={"search"})
        trace = Trace(
            steps=(
                _step(call_id="c0", tool="shell.run", content=1),
                _step(call_id="c1", tool="shell.run", content=2),
                _step(call_id="c2", tool="search", content={"hits": []}),
                _step(call_id="c3", tool="search", content={"hits": [1]}),
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        counts = report.counts()
        # shell.run calls both ABSTAIN (not in set)
        # First search ABSTAINs, second search FAILs
        assert counts[VerdictStatus.ABSTAIN] == 3
        assert counts[VerdictStatus.FAIL] == 1


class TestDirectCheckFallbackPath:
    """Calling `inv.check()` outside a Harness (no `prepare` run) must still work."""

    def test_direct_check_without_prepare_uses_linear_scan_fallback(self) -> None:
        inv = IdempotencyReplay()
        trace = Trace(
            steps=(
                _step(call_id="c0", content={"n": 1}),
                _step(call_id="c1", content={"n": 2}),  # same args, diff response
            )
        )
        # Call check on step 1 directly, bypassing the Harness → no prepare.
        ctx = CheckContext(trace=trace, step_index=1)
        verdict = inv.check(trace.steps[1].call, trace.steps[1].response, ctx)
        assert verdict.failed

    def test_prepare_populates_index_then_reset_clears(self) -> None:
        inv = IdempotencyReplay()
        trace = Trace(
            steps=(
                _step(call_id="c0", content={"n": 1}),
                _step(call_id="c1", content={"n": 2}),
            )
        )
        inv.prepare(trace)
        # Index keyed by step_index, not call_id — call_id is user-supplied
        # and not required to be unique within a trace.
        assert 0 in inv._first_by_step_index  # type: ignore[attr-defined]
        assert 1 in inv._first_by_step_index  # type: ignore[attr-defined]
        inv.reset()
        assert inv._first_by_step_index == {}  # type: ignore[attr-defined]

    def test_duplicate_call_ids_do_not_corrupt_verdicts(self) -> None:
        # Regression: an earlier prepare-index design keyed by call_id;
        # two steps sharing a call_id would overwrite the earlier entry
        # and flip its verdict. Now keyed by step_index (unique).
        inv = IdempotencyReplay()
        trace = Trace(
            steps=(
                # First call to search(q=x) with response {n: 1} — ABSTAIN (first)
                _step(call_id="dup", content={"n": 1}, arguments={"q": "x"}),
                # Same call, different response — FAIL
                _step(call_id="dup", content={"n": 2}, arguments={"q": "x"}),
                # Different args — ABSTAIN (first of its key)
                _step(call_id="dup", content={"n": 3}, arguments={"q": "y"}),
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        statuses = [v.status for v in report.verdicts]
        assert statuses == [VerdictStatus.ABSTAIN, VerdictStatus.FAIL, VerdictStatus.ABSTAIN]
