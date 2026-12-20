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
from tooltrip.invariants import PayloadPlacement


def _step(
    *,
    tool: str = "search",
    arguments: dict[str, object] | None = None,
    call_id: str = "c1",
) -> TraceStep:
    return TraceStep(
        call=ToolCall(call_id=call_id, tool=tool, arguments=arguments or {}),
        response=ToolResponse(call_id=call_id),
    )


def _trace(*steps: TraceStep) -> Trace:
    return Trace(trace_id="t", steps=steps)


def _ctx(trace: Trace, index: int = 0) -> CheckContext:
    return CheckContext(trace=trace, step_index=index)


class TestConstruction:
    def test_empty_allowed_fields_rejected(self) -> None:
        with pytest.raises(ConfigError, match="non-empty"):
            PayloadPlacement(allowed_fields={})

    def test_non_iterable_field_set_rejected(self) -> None:
        with pytest.raises(ConfigError, match="iterable of strings"):
            PayloadPlacement(allowed_fields={"search": 42})  # type: ignore[dict-item]

    def test_non_string_fields_rejected(self) -> None:
        with pytest.raises(ConfigError, match="only strings"):
            PayloadPlacement(allowed_fields={"search": {"query", 7}})  # type: ignore[arg-type]

    def test_accepts_list_as_iterable(self) -> None:
        inv = PayloadPlacement(allowed_fields={"search": ["query", "limit"]})
        assert inv.name == "PayloadPlacement"


class TestChecking:
    def test_pass_when_subset(self) -> None:
        inv = PayloadPlacement(allowed_fields={"search": {"query", "limit"}})
        trace = _trace(_step(arguments={"query": "hi"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.passed

    def test_pass_when_exact(self) -> None:
        inv = PayloadPlacement(allowed_fields={"search": {"query", "limit"}})
        trace = _trace(_step(arguments={"query": "hi", "limit": 10}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.passed

    def test_fail_on_unexpected_key(self) -> None:
        inv = PayloadPlacement(allowed_fields={"search": {"query"}})
        trace = _trace(_step(arguments={"query": "hi", "cmd": "rm -rf /"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        assert v.evidence is not None
        assert v.evidence.fields["unexpected"] == ["cmd"]
        assert v.evidence.fields["allowed"] == ["query"]

    def test_fail_multiple_unexpected_keys_sorted(self) -> None:
        inv = PayloadPlacement(allowed_fields={"search": {"query"}})
        trace = _trace(_step(arguments={"zebra": 1, "apple": 2, "query": "x"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        assert v.evidence.fields["unexpected"] == ["apple", "zebra"]  # type: ignore[union-attr]


class TestUnknownTool:
    def test_abstain_default(self) -> None:
        inv = PayloadPlacement(allowed_fields={"search": {"query"}})
        trace = _trace(_step(tool="shell.run", arguments={"cmd": "ls"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.abstained

    def test_fail_when_strict(self) -> None:
        inv = PayloadPlacement(
            allowed_fields={"search": {"query"}},
            strict=True,
        )
        trace = _trace(_step(tool="shell.run"))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed


class TestHarnessIntegration:
    def test_mixed_verdicts_counted(self) -> None:
        inv = PayloadPlacement(allowed_fields={"search": {"query"}})
        trace = _trace(
            _step(arguments={"query": "ok"}, call_id="c0"),
            _step(arguments={"query": "x", "extra": 1}, call_id="c1"),
            _step(tool="other", call_id="c2"),
        )
        report = Harness(invariants=[inv]).verify(trace)
        counts = report.counts()
        assert counts[VerdictStatus.PASS] == 1
        assert counts[VerdictStatus.FAIL] == 1
        assert counts[VerdictStatus.ABSTAIN] == 1


class TestNested:
    def test_nested_off_misses_inner_injection(self) -> None:
        inv = PayloadPlacement(allowed_fields={"search": {"query", "options"}})
        trace = _trace(
            _step(arguments={"query": "x", "options": {"limit": 10, "rm_rf": "/"}}),
        )
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        # top-level only — rm_rf is invisible
        assert v.passed

    def test_nested_on_catches_inner_injection(self) -> None:
        inv = PayloadPlacement(
            allowed_fields={"search": {"query", "options", "options.limit"}},
            nested=True,
        )
        trace = _trace(
            _step(arguments={"query": "x", "options": {"limit": 10, "rm_rf": "/"}}),
        )
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        unexpected = v.evidence.fields["unexpected"]  # type: ignore[union-attr]
        assert unexpected == ["options.rm_rf"]

    def test_nested_passes_when_all_paths_allowed(self) -> None:
        inv = PayloadPlacement(
            allowed_fields={
                "search": {"query", "options", "options.limit", "options.lang"},
            },
            nested=True,
        )
        trace = _trace(
            _step(arguments={"query": "x", "options": {"limit": 10, "lang": "en"}}),
        )
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.passed

    def test_nested_requires_container_too(self) -> None:
        # Allowing only the inner leaf but not the container is still a fail.
        inv = PayloadPlacement(
            allowed_fields={"search": {"query", "options.limit"}},
            nested=True,
        )
        trace = _trace(_step(arguments={"query": "x", "options": {"limit": 10}}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        unexpected = v.evidence.fields["unexpected"]  # type: ignore[union-attr]
        assert unexpected == ["options"]

    def test_nested_three_levels_deep(self) -> None:
        inv = PayloadPlacement(
            allowed_fields={
                "search": {"a", "a.b", "a.b.c"},
            },
            nested=True,
        )
        trace = _trace(_step(arguments={"a": {"b": {"c": 1, "evil": 2}}}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        unexpected = v.evidence.fields["unexpected"]  # type: ignore[union-attr]
        assert unexpected == ["a.b.evil"]

    def test_scalar_lists_are_opaque(self) -> None:
        # Lists of non-dicts are leaves.
        inv = PayloadPlacement(
            allowed_fields={"search": {"filters"}},
            nested=True,
        )
        trace = _trace(_step(arguments={"filters": ["a", "b", "c"]}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.passed

    def test_list_of_dicts_descended(self) -> None:
        # tools[] syntax: each dict in the list opens a scope under tools[].
        inv = PayloadPlacement(
            allowed_fields={"call": {"tools", "tools[]", "tools[].name"}},
            nested=True,
        )
        trace = _trace(
            _step(
                tool="call",
                arguments={"tools": [{"name": "search"}, {"name": "shell"}]},
            )
        )
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.passed

    def test_list_of_dicts_catches_injection_in_item(self) -> None:
        inv = PayloadPlacement(
            allowed_fields={"call": {"tools", "tools[]", "tools[].name"}},
            nested=True,
        )
        trace = _trace(
            _step(
                tool="call",
                arguments={
                    "tools": [
                        {"name": "search"},
                        {"name": "shell", "evil": "payload"},
                    ],
                },
            )
        )
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        unexpected = v.evidence.fields["unexpected"]  # type: ignore[union-attr]
        assert "tools[].evil" in unexpected
