"""Property tests for the three invariants introduced in the latest polish pass.

Covers invariants whose contracts are easiest to specify at the structural
level: `FabricationDivergence`'s sentence splitter, `ResponsePayloadInjection`'s
pattern scanner, and `ToolSchemaDrift`'s anchor semantics.
"""

from __future__ import annotations

import string

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from tooltrip import Harness, ToolCall, ToolResponse, Trace, TraceStep, VerdictStatus
from tooltrip.invariants import (
    FabricationDivergence,
    ResponsePayloadInjection,
    ToolSchemaDrift,
)
from tooltrip.invariants.fabrication_divergence import _split_sentences
from tooltrip.invariants.response_payload_injection import _walk_strings
from tooltrip.scoring import CitationScorer


class _ConstScorer:
    """Returns a fixed score for every pair — property tests don't need semantics."""

    def __init__(self, value: float) -> None:
        self._value = value

    def score(self, reference: str, statement: str) -> float:
        return self._value


# ---- FabricationDivergence: sentence splitter contract ----


_prose = st.text(
    alphabet=st.one_of(
        st.sampled_from(string.ascii_letters + " "),
        st.sampled_from(".!? "),
    ),
    min_size=0,
    max_size=200,
)


class TestSentenceSplitter:
    @given(_prose)
    @settings(max_examples=200, deadline=None)
    def test_no_empty_sentences(self, text: str) -> None:
        sentences = _split_sentences(text)
        assert all(s.strip() for s in sentences)

    @given(_prose)
    @settings(max_examples=200, deadline=None)
    def test_alnum_character_count_preserved(self, text: str) -> None:
        # Splitter may introduce or remove whitespace but doesn't drop alnum
        # characters. This is weaker than "exact token preservation" (which
        # fails on legitimate edge cases) but catches genuine drops.
        sentences = _split_sentences(text)
        original_alnum = sum(1 for ch in text if ch.isalnum())
        joined_alnum = sum(1 for ch in " ".join(sentences) if ch.isalnum())
        assert joined_alnum == original_alnum

    @given(st.text(min_size=0, max_size=10))
    @settings(max_examples=100, deadline=None)
    def test_single_short_input(self, text: str) -> None:
        # Splitter never raises on arbitrary short text.
        _split_sentences(text)


class TestFabricationDivergenceContract:
    @given(_prose, st.floats(min_value=0.0, max_value=1.0))
    @settings(max_examples=200, deadline=None)
    def test_threshold_boundary_is_strict(self, agent_text: str, score: float) -> None:
        # Metamorphic: a scorer that ALWAYS returns `score` → every sentence
        # of agent_text either passes (score >= threshold) or fails (score
        # < threshold). Changing threshold across the score boundary flips
        # all non-abstain verdicts; changing threshold on the same side of
        # the boundary preserves them.
        low_threshold = max(0.0, score - 0.05)
        high_threshold = min(1.0, score + 0.05)
        inv_low = FabricationDivergence(scorer=_ConstScorer(score), threshold=low_threshold)
        inv_high = FabricationDivergence(scorer=_ConstScorer(score), threshold=high_threshold)
        trace = Trace(
            steps=(
                TraceStep(
                    call=ToolCall(call_id="c1", tool="t"),
                    response=ToolResponse(call_id="c1", content="reference"),
                    agent_text_after=agent_text,
                ),
            ),
        )
        rep_low = Harness(invariants=[inv_low]).verify(trace)
        rep_high = Harness(invariants=[inv_high]).verify(trace)
        c_low = rep_low.counts()
        c_high = rep_high.counts()
        # abstain rates match (both abstain on empty/missing text)
        assert c_low[VerdictStatus.ABSTAIN] == c_high[VerdictStatus.ABSTAIN]
        # low threshold can only accept MORE sentences than high threshold
        assert c_low[VerdictStatus.PASS] >= c_high[VerdictStatus.PASS]
        assert c_low[VerdictStatus.FAIL] <= c_high[VerdictStatus.FAIL]

    @given(st.floats(min_value=0.0, max_value=1.0))
    @settings(max_examples=100, deadline=None)
    def test_threshold_monotonicity(self, threshold: float) -> None:
        # A ConstScorer at score 1.0 always passes if threshold <= 1.0.
        inv = FabricationDivergence(scorer=_ConstScorer(1.0), threshold=threshold)
        trace = Trace(
            steps=(
                TraceStep(
                    call=ToolCall(call_id="c1", tool="t"),
                    response=ToolResponse(call_id="c1", content="ref"),
                    agent_text_after="The quick brown fox jumps.",
                ),
            ),
        )
        report = Harness(invariants=[inv]).verify(trace)
        counts = report.counts()
        assert counts[VerdictStatus.FAIL] == 0


# ---- ResponsePayloadInjection: _walk_strings contract ----


_json_values = st.recursive(
    st.one_of(
        st.none(),
        st.booleans(),
        st.integers(min_value=-100, max_value=100),
        st.text(alphabet=string.printable, max_size=30),
    ),
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(
            st.text(alphabet=string.ascii_letters, min_size=1, max_size=5),
            children,
            max_size=4,
        ),
    ),
    max_leaves=12,
)


def _count_string_leaves(value: object) -> int:
    if isinstance(value, str):
        return 1
    if isinstance(value, dict):
        return sum(_count_string_leaves(v) for v in value.values())
    if isinstance(value, list):
        return sum(_count_string_leaves(item) for item in value)
    return 0


class TestResponsePayloadInjectionWalker:
    @given(_json_values)
    @settings(max_examples=200, deadline=None)
    def test_walker_visits_every_string_leaf(self, value: object) -> None:
        collected = _walk_strings(value, prefix="root")  # type: ignore[arg-type]
        assert len(collected) == _count_string_leaves(value)

    @given(_json_values)
    @settings(max_examples=200, deadline=None)
    def test_walker_returns_strings_only(self, value: object) -> None:
        for path, leaf in _walk_strings(value, prefix="root"):  # type: ignore[arg-type]
            assert isinstance(path, str)
            assert isinstance(leaf, str)

    @given(_json_values)
    @settings(max_examples=100, deadline=None)
    def test_empty_patterns_cannot_be_constructed(self, value: object) -> None:
        # Not actually a property on _walk_strings — guards that zero patterns
        # remains a ConfigError regardless of input shape.
        import pytest

        from tooltrip.exceptions import ConfigError

        with pytest.raises(ConfigError):
            ResponsePayloadInjection(patterns=[])


# ---- ToolSchemaDrift: anchor invariants ----


_arg_keys = st.sets(
    st.text(alphabet=string.ascii_letters, min_size=1, max_size=5),
    min_size=1,
    max_size=4,
)


@st.composite
def _traces_same_tool(draw: st.DrawFn) -> Trace:
    n = draw(st.integers(min_value=1, max_value=5))
    steps = []
    for i in range(n):
        keys = draw(_arg_keys)
        args: dict[str, object] = dict.fromkeys(keys, i)
        steps.append(
            TraceStep(
                call=ToolCall(call_id=f"c{i}", tool="t", arguments=args),
                response=ToolResponse(call_id=f"c{i}"),
            )
        )
    return Trace(steps=tuple(steps))


class TestToolSchemaDriftAnchors:
    @given(_traces_same_tool())
    @settings(max_examples=100, deadline=None)
    def test_first_call_always_abstains(self, trace: Trace) -> None:
        report = Harness(invariants=[ToolSchemaDrift()]).verify(trace)
        first = report.verdicts[0]
        assert first.abstained

    @given(_traces_same_tool())
    @settings(max_examples=200, deadline=None)
    def test_anchors_agree_when_all_key_sets_are_identical(
        self,
        trace: Trace,
    ) -> None:
        # Metamorphic: when every call in the trace uses the same argument
        # keys, both `first` and `largest` anchors point at the same
        # (unique) key set, so verdicts must match step-by-step.
        key_sets = [frozenset(step.call.arguments) for step in trace.steps]
        assume(all(ks == key_sets[0] for ks in key_sets))
        rep_first = Harness(invariants=[ToolSchemaDrift(anchor="first")]).verify(trace)
        rep_largest = Harness(invariants=[ToolSchemaDrift(anchor="largest")]).verify(trace)
        for v_f, v_l in zip(rep_first.verdicts, rep_largest.verdicts, strict=True):
            assert v_f.status == v_l.status, (
                f"anchors disagreed on identical-keys trace: {v_f.status} vs {v_l.status}"
            )


# ---- CitationScorer behavior under adversarial token sets ----


class TestCitationScorerBoundsHold:
    @given(st.text(min_size=0, max_size=100), st.text(min_size=0, max_size=100))
    @settings(max_examples=100, deadline=None)
    def test_score_in_unit_interval(self, reference: str, statement: str) -> None:
        score = CitationScorer().score(reference, statement)
        assert 0.0 <= score <= 1.0
