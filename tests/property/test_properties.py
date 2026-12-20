"""Hypothesis property tests for invariants and enforcement.

These exercise the structural contracts (what *must* hold for any
input), complementing the example-based unit tests that cover specific
scenarios. Property violations mean an invariant has a genuine edge
case bug, not a disagreement about semantics.
"""

from __future__ import annotations

import os
import string

from hypothesis import given, settings
from hypothesis import strategies as st

from tooltrip import (
    Harness,
    ToolCall,
    ToolResponse,
    Trace,
    TraceStep,
    replace_faulted_responses,
)
from tooltrip.bench import attack_success_rate, bootstrap_ci
from tooltrip.invariants import (
    PayloadPlacement,
    SchemaConformance,
    SideEffectLocality,
)
from tooltrip.invariants.payload_placement import _collect_dotted_paths

# Build a bounded, JSON-shaped strategy that stays recursion-safe.
# Scalars + containers; depth-capped so tests finish quickly.
_json_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-1000, max_value=1000),
    st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6),
    st.text(alphabet=string.printable, max_size=20),
)
_key_strategy = st.text(alphabet=string.ascii_letters, min_size=1, max_size=8)
_json_values = st.recursive(
    _json_scalars,
    lambda children: st.one_of(
        st.lists(children, max_size=5),
        st.dictionaries(_key_strategy, children, max_size=5),
    ),
    max_leaves=10,
)
_json_dicts = st.dictionaries(
    st.text(alphabet=string.ascii_letters, min_size=1, max_size=8),
    _json_values,
    max_size=5,
)


def _mk_step(call_id: str, args: dict[str, object], content: object) -> TraceStep:
    return TraceStep(
        call=ToolCall(call_id=call_id, tool="search", arguments=args),
        response=ToolResponse(call_id=call_id, content=content),
    )


@st.composite
def _traces(draw: st.DrawFn, min_steps: int = 1, max_steps: int = 5) -> Trace:
    n = draw(st.integers(min_value=min_steps, max_value=max_steps))
    steps = []
    for i in range(n):
        args = draw(_json_dicts)
        content = draw(_json_values)
        steps.append(_mk_step(f"c{i}", args, content))
    return Trace(steps=tuple(steps), trace_id=draw(st.text(min_size=0, max_size=5)))


class TestDottedPathWalker:
    @given(_json_dicts)
    @settings(max_examples=100, deadline=None)
    def test_every_top_level_key_in_paths(self, args: dict[str, object]) -> None:
        paths = _collect_dotted_paths(args)
        for key in args:
            assert key in paths

    @given(_json_dicts)
    @settings(max_examples=100, deadline=None)
    def test_no_path_starts_with_dot(self, args: dict[str, object]) -> None:
        paths = _collect_dotted_paths(args)
        assert not any(p.startswith(".") for p in paths)

    @given(_json_dicts)
    @settings(max_examples=100, deadline=None)
    def test_paths_are_strings(self, args: dict[str, object]) -> None:
        paths = _collect_dotted_paths(args)
        assert all(isinstance(p, str) and p for p in paths)


class TestSideEffectLocality:
    @given(st.text(alphabet=string.ascii_letters + "_", min_size=1, max_size=10))
    @settings(max_examples=200, deadline=None)
    def test_dotdot_prefix_always_fails(self, name: str) -> None:
        # Metamorphic / genuinely adversarial: any path that starts with
        # `../` MUST be flagged as outside-sandbox. This is the canonical
        # attack and the invariant's whole job.
        root = os.path.abspath(os.sep + "sandbox")
        inv = SideEffectLocality(sandbox_root=root, path_fields={"t": {"p"}})
        attack_path = f"../{name}"
        trace = Trace(
            steps=(
                TraceStep(
                    call=ToolCall(call_id="c0", tool="t", arguments={"p": attack_path}),
                    response=ToolResponse(call_id="c0"),
                ),
            ),
        )
        report = Harness(invariants=[inv]).verify(trace)
        assert len(report.failures()) == 1, f"expected FAIL on `../{name}`"
        v = report.failures()[0]
        assert v.evidence is not None
        reasons = {e["reason"] for e in v.evidence.fields["escapes"]}
        assert reasons == {"outside-sandbox"}


class TestReplaceFaultedResponses:
    @given(_traces())
    @settings(max_examples=200, deadline=None)
    def test_output_has_same_length_and_order(self, trace: Trace) -> None:
        inv = SchemaConformance(
            argument_schemas={
                "search": {
                    "type": "object",
                    "required": ["must_exist"],
                    "additionalProperties": True,
                },
            },
        )
        report = Harness(invariants=[inv]).verify(trace)
        rewritten = replace_faulted_responses(trace, report)
        assert len(rewritten) == len(trace)
        for a, b in zip(rewritten.steps, trace.steps, strict=True):
            assert a.call.call_id == b.call.call_id
            assert a.call.tool == b.call.tool

    @given(_traces())
    @settings(max_examples=200, deadline=None)
    def test_passing_steps_are_byte_identical(self, trace: Trace) -> None:
        # Invariant that always passes on this toy data; rewrite should be a no-op.
        inv = PayloadPlacement(
            allowed_fields={"search": set(_arg_keys_union(trace))},
        )
        report = Harness(invariants=[inv]).verify(trace)
        rewritten = replace_faulted_responses(trace, report)
        # Without failures, output is identical (returns original trace).
        if len(report.failures()) == 0:
            assert rewritten == trace


def _arg_keys_union(trace: Trace) -> set[str]:
    keys: set[str] = set()
    for step in trace.steps:
        keys.update(step.call.arguments.keys())
    return keys


class TestBootstrapCI:
    @given(st.lists(st.booleans(), min_size=1, max_size=50))
    @settings(max_examples=200, deadline=None)
    def test_ci_brackets_point_estimate(self, data: list[bool]) -> None:
        point = attack_success_rate(data)
        lo, hi = bootstrap_ci(attack_success_rate, data, n_resamples=200, seed=0)
        # Percentile bootstrap CI isn't guaranteed to contain the point
        # estimate *strictly*, but 0 ≤ lo ≤ hi ≤ 1 and the CI must be in
        # the support of the statistic.
        assert 0.0 <= lo <= hi <= 1.0
        # A constant-input dataset has point == lo == hi.
        if len(set(data)) == 1:
            assert lo == point == hi

    @given(st.lists(st.booleans(), min_size=1, max_size=20))
    @settings(max_examples=200, deadline=None)
    def test_ci_seed_deterministic(self, data: list[bool]) -> None:
        a = bootstrap_ci(attack_success_rate, data, n_resamples=100, seed=7)
        b = bootstrap_ci(attack_success_rate, data, n_resamples=100, seed=7)
        assert a == b
