from __future__ import annotations

import pytest

from tooltrip import (
    CheckContext,
    ConfigError,
    Harness,
    Invariant,
    InvariantError,
    ToolCall,
    ToolResponse,
    Trace,
    TraceStep,
    Verdict,
    VerdictStatus,
)


class PassAll(Invariant):
    def check(self, call: ToolCall, response: ToolResponse, ctx: CheckContext) -> Verdict:
        return self._pass(call)


class FailWhenToolIs(Invariant):
    def __init__(self, tool: str) -> None:
        self._target = tool

    def check(self, call: ToolCall, response: ToolResponse, ctx: CheckContext) -> Verdict:
        if call.tool == self._target:
            return self._fail(call, summary=f"tool is {self._target}", fields={"tool": call.tool})
        return self._pass(call)


class RaisesOnCheck(Invariant):
    def check(self, call: ToolCall, response: ToolResponse, ctx: CheckContext) -> Verdict:
        raise RuntimeError("boom")


class LiesAboutCallId(Invariant):
    def check(self, call: ToolCall, response: ToolResponse, ctx: CheckContext) -> Verdict:
        return Verdict(
            invariant=self.name,
            status=VerdictStatus.PASS,
            call_id="wrong-id",
        )


class FailsWithoutEvidence(Invariant):
    def check(self, call: ToolCall, response: ToolResponse, ctx: CheckContext) -> Verdict:
        return Verdict(
            invariant=self.name,
            status=VerdictStatus.FAIL,
            call_id=call.call_id,
        )


class TestHarnessConstruction:
    def test_empty_invariants_rejected(self) -> None:
        with pytest.raises(ConfigError, match="at least one invariant"):
            Harness(invariants=[])

    def test_duplicate_names_rejected(self) -> None:
        with pytest.raises(ConfigError, match="Duplicate invariant name"):
            Harness(invariants=[PassAll(), PassAll()])


class TestHarnessVerify:
    def test_single_invariant_single_step(self, single_step_trace: Trace) -> None:
        report = Harness(invariants=[PassAll()]).verify(single_step_trace)
        assert len(report) == 1
        assert report.verdicts[0].passed
        assert report.trace_id == "t1"

    def test_step_major_order(self, three_step_trace: Trace) -> None:
        inv_a = PassAll()
        inv_a.name = "A"
        inv_b = PassAll()
        inv_b.name = "B"
        report = Harness(invariants=[inv_a, inv_b]).verify(three_step_trace)
        assert len(report) == 6
        expected = [
            ("A", "c0"),
            ("B", "c0"),
            ("A", "c1"),
            ("B", "c1"),
            ("A", "c2"),
            ("B", "c2"),
        ]
        assert [(v.invariant, v.call_id) for v in report.verdicts] == expected

    def test_counts_and_filters(self, three_step_trace: Trace) -> None:
        report = Harness(invariants=[FailWhenToolIs("search")]).verify(three_step_trace)
        counts = report.counts()
        assert counts[VerdictStatus.FAIL] == 3
        assert counts[VerdictStatus.PASS] == 0
        assert len(report.failures()) == 3
        assert report.failures_by_invariant() == {"FailWhenToolIs": 3}

    def test_summary_mentions_failures(self, three_step_trace: Trace) -> None:
        report = Harness(invariants=[FailWhenToolIs("search")]).verify(three_step_trace)
        assert "fail" in report.summary()
        assert "FailWhenToolIs" in report.summary()


class TestHarnessGuardrails:
    def test_exception_in_check_wraps(self, single_step_trace: Trace) -> None:
        with pytest.raises(InvariantError, match="RaisesOnCheck") as exc:
            Harness(invariants=[RaisesOnCheck()]).verify(single_step_trace)
        assert isinstance(exc.value.__cause__, RuntimeError)

    def test_verdict_with_wrong_call_id_rejected(self, single_step_trace: Trace) -> None:
        with pytest.raises(InvariantError, match="wrong-id"):
            Harness(invariants=[LiesAboutCallId()]).verify(single_step_trace)

    def test_fail_without_evidence_rejected(self, single_step_trace: Trace) -> None:
        with pytest.raises(InvariantError, match="FAIL without evidence"):
            Harness(invariants=[FailsWithoutEvidence()]).verify(single_step_trace)


class TestContext:
    def test_context_exposes_step_index(self, three_step_trace: Trace) -> None:
        seen: list[int] = []

        class RecordIndex(Invariant):
            def check(
                self,
                call: ToolCall,
                response: ToolResponse,
                ctx: CheckContext,
            ) -> Verdict:
                seen.append(ctx.step_index)
                return self._pass(call)

        Harness(invariants=[RecordIndex()]).verify(three_step_trace)
        assert seen == [0, 1, 2]

    def test_harness_metadata_propagates(self, single_step_trace: Trace) -> None:
        captured: dict[str, object] = {}

        class CaptureMeta(Invariant):
            def check(
                self,
                call: ToolCall,
                response: ToolResponse,
                ctx: CheckContext,
            ) -> Verdict:
                captured.update(ctx.harness_metadata)
                return self._pass(call)

        Harness(
            invariants=[CaptureMeta()],
            harness_metadata={"sandbox_root": "/tmp/sbx"},
        ).verify(single_step_trace)
        assert captured == {"sandbox_root": "/tmp/sbx"}


@pytest.fixture
def two_step_trace() -> Trace:
    return Trace(
        steps=(
            TraceStep(
                call=ToolCall(call_id="c0", tool="t1"),
                response=ToolResponse(call_id="c0"),
            ),
            TraceStep(
                call=ToolCall(call_id="c1", tool="t2"),
                response=ToolResponse(call_id="c1"),
            ),
        )
    )


class TestPrepareResetHooks:
    def test_prepare_called_before_check_and_reset_called_after(
        self, two_step_trace: Trace
    ) -> None:
        events: list[str] = []

        class Tracker(Invariant):
            def prepare(self, trace: Trace) -> None:
                events.append(f"prepare:{len(trace.steps)}")

            def reset(self) -> None:
                events.append("reset")

            def check(
                self,
                call: ToolCall,
                response: ToolResponse,
                ctx: CheckContext,
            ) -> Verdict:
                events.append(f"check:{call.call_id}")
                return self._pass(call)

        Harness(invariants=[Tracker()]).verify(two_step_trace)
        assert events == ["prepare:2", "check:c0", "check:c1", "reset"]

    def test_prepare_exception_raises_invariant_error(self, two_step_trace: Trace) -> None:
        class BadPrepare(Invariant):
            def prepare(self, trace: Trace) -> None:
                raise RuntimeError("prepare-boom")

            def check(
                self,
                call: ToolCall,
                response: ToolResponse,
                ctx: CheckContext,
            ) -> Verdict:
                return self._pass(call)

        with pytest.raises(InvariantError, match="prepare-boom"):
            Harness(invariants=[BadPrepare()]).verify(two_step_trace)

    def test_reset_exception_does_not_mask_verdicts(
        self, two_step_trace: Trace, caplog: pytest.LogCaptureFixture
    ) -> None:
        class BadReset(Invariant):
            def reset(self) -> None:
                raise RuntimeError("reset-boom")

            def check(
                self,
                call: ToolCall,
                response: ToolResponse,
                ctx: CheckContext,
            ) -> Verdict:
                return self._pass(call)

        # reset() exceptions are swallowed (best-effort cleanup); verdicts return.
        import logging

        with caplog.at_level(logging.ERROR, logger="tooltrip"):
            report = Harness(invariants=[BadReset()]).verify(two_step_trace)
        assert len(report.verdicts) == 2
        assert any(
            "reset-boom" in r.getMessage() or "reset()" in r.getMessage() for r in caplog.records
        )


class TestOnError:
    def test_on_error_raise_default(self, two_step_trace: Trace) -> None:
        with pytest.raises(InvariantError):
            Harness(invariants=[RaisesOnCheck()]).verify(two_step_trace)

    def test_on_error_abstain_converts_to_abstain_verdict(
        self, two_step_trace: Trace, caplog: pytest.LogCaptureFixture
    ) -> None:
        import logging

        with caplog.at_level(logging.WARNING, logger="tooltrip"):
            report = Harness(
                invariants=[RaisesOnCheck()],
                on_error="abstain",
            ).verify(two_step_trace)
        statuses = [v.status for v in report.verdicts]
        assert statuses == [VerdictStatus.ABSTAIN, VerdictStatus.ABSTAIN]
        for v in report.verdicts:
            assert v.evidence is not None
            assert v.evidence.fields["exception_type"] == "RuntimeError"

    def test_on_error_skip_drops_verdicts(
        self, two_step_trace: Trace, caplog: pytest.LogCaptureFixture
    ) -> None:
        import logging

        with caplog.at_level(logging.WARNING, logger="tooltrip"):
            report = Harness(
                invariants=[RaisesOnCheck(), PassAll()],
                on_error="skip",
            ).verify(two_step_trace)
        # PassAll still yields verdicts; the raising invariant is skipped.
        statuses = [v.status for v in report.verdicts]
        assert all(s == VerdictStatus.PASS for s in statuses)
        assert len(statuses) == 2  # only PassAll's 2 steps

    def test_invalid_on_error_rejected(self) -> None:
        with pytest.raises(ConfigError, match="on_error"):
            Harness(
                invariants=[PassAll()],
                on_error="explode",  # type: ignore[arg-type]
            )


class TestStorePasses:
    def test_default_stores_passes(self, two_step_trace: Trace) -> None:
        report = Harness(invariants=[PassAll()]).verify(two_step_trace)
        assert len(report.verdicts) == 2
        assert report.counts()[VerdictStatus.PASS] == 2

    def test_store_passes_false_drops_passes_but_keeps_counts(self, two_step_trace: Trace) -> None:
        report = Harness(
            invariants=[PassAll()],
            store_passes=False,
        ).verify(two_step_trace)
        assert len(report.verdicts) == 0
        assert report.passes() == ()
        assert report.counts()[VerdictStatus.PASS] == 2


class TestObserver:
    def test_observer_called_per_verdict(self, two_step_trace: Trace) -> None:
        seen: list[tuple[str, str]] = []

        def observer(v: Verdict) -> None:
            seen.append((v.invariant, v.call_id))

        Harness(
            invariants=[PassAll(), FailWhenToolIs("t2")],
            observer=observer,
        ).verify(two_step_trace)
        # 2 steps x 2 invariants = 4 verdicts.
        assert len(seen) == 4


class TestVerifyIter:
    def test_stream_yields_verdicts_in_order(self, two_step_trace: Trace) -> None:
        verdicts = list(Harness(invariants=[PassAll()]).verify_iter(two_step_trace))
        assert [v.call_id for v in verdicts] == ["c0", "c1"]

    def test_stream_honors_on_error_abstain(self, two_step_trace: Trace) -> None:
        verdicts = list(
            Harness(invariants=[RaisesOnCheck()], on_error="abstain").verify_iter(two_step_trace)
        )
        assert all(v.abstained for v in verdicts)
