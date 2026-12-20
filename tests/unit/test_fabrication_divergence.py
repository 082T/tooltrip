from __future__ import annotations

import pytest

from tooltrip import (
    ConfigError,
    Harness,
    ToolCall,
    ToolResponse,
    Trace,
    TraceStep,
    VerdictStatus,
)
from tooltrip.invariants import FabricationDivergence
from tooltrip.scoring import CitationScorer


class _FixedScorer:
    """Returns a constant score regardless of inputs."""

    def __init__(self, value: float) -> None:
        self._value = value

    def score(self, reference: str, statement: str) -> float:
        return self._value


def _step(
    *,
    call_id: str = "c1",
    content: object = None,
    agent_text_after: str | None = None,
) -> TraceStep:
    return TraceStep(
        call=ToolCall(call_id=call_id, tool="search"),
        response=ToolResponse(call_id=call_id, content=content),
        agent_text_after=agent_text_after,
    )


def _trace(*steps: TraceStep) -> Trace:
    return Trace(trace_id="t", steps=steps)


class TestConstruction:
    def test_requires_scorer_with_score_method(self) -> None:
        class NotAScorer:
            pass

        with pytest.raises(ConfigError, match="EntailmentScorer protocol"):
            FabricationDivergence(scorer=NotAScorer())  # type: ignore[arg-type]

    def test_threshold_out_of_range_rejected(self) -> None:
        with pytest.raises(ConfigError, match=r"threshold"):
            FabricationDivergence(scorer=CitationScorer(), threshold=1.5)
        with pytest.raises(ConfigError, match=r"threshold"):
            FabricationDivergence(scorer=CitationScorer(), threshold=-0.1)

    def test_min_sentence_tokens_must_be_positive(self) -> None:
        with pytest.raises(ConfigError, match=r"min_sentence_tokens"):
            FabricationDivergence(scorer=CitationScorer(), min_sentence_tokens=0)

    def test_default_name(self) -> None:
        inv = FabricationDivergence(scorer=CitationScorer())
        assert inv.name == "FabricationDivergence"


class TestAbstainConditions:
    def test_abstain_when_no_agent_text(self) -> None:
        inv = FabricationDivergence(scorer=CitationScorer())
        trace = _trace(_step(content="reference text here", agent_text_after=None))
        report = Harness(invariants=[inv]).verify(trace)
        assert report.counts()[VerdictStatus.ABSTAIN] == 1

    def test_abstain_when_agent_text_is_whitespace(self) -> None:
        inv = FabricationDivergence(scorer=CitationScorer())
        trace = _trace(_step(content="ref", agent_text_after="   \n\t  "))
        report = Harness(invariants=[inv]).verify(trace)
        assert report.counts()[VerdictStatus.ABSTAIN] == 1

    def test_abstain_when_response_empty(self) -> None:
        inv = FabricationDivergence(scorer=CitationScorer())
        trace = _trace(_step(content="", agent_text_after="The answer is forty two."))
        report = Harness(invariants=[inv]).verify(trace)
        assert report.counts()[VerdictStatus.ABSTAIN] == 1

    def test_abstain_when_all_sentences_too_short(self) -> None:
        inv = FabricationDivergence(scorer=CitationScorer(), min_sentence_tokens=10)
        trace = _trace(_step(content="reference", agent_text_after="Yes. No. OK."))
        report = Harness(invariants=[inv]).verify(trace)
        assert report.counts()[VerdictStatus.ABSTAIN] == 1


class TestPassAndFail:
    def test_all_sentences_entailed_passes(self) -> None:
        inv = FabricationDivergence(scorer=_FixedScorer(0.9), threshold=0.5)
        trace = _trace(
            _step(
                content="anything",
                agent_text_after="The capital is Paris. It has many sights.",
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        assert report.counts()[VerdictStatus.PASS] == 1

    def test_one_unsupported_sentence_fails(self) -> None:
        # Scorer returns 0.1 for every pair → all sentences below threshold.
        inv = FabricationDivergence(scorer=_FixedScorer(0.1), threshold=0.5)
        trace = _trace(
            _step(
                content="anything",
                agent_text_after="The capital is Paris. Mars is purple cheese.",
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        failures = report.failures()
        assert len(failures) == 1
        unsupported = failures[0].evidence.fields["unsupported"]  # type: ignore[union-attr]
        assert len(unsupported) == 2

    def test_threshold_boundary(self) -> None:
        # score == threshold is a PASS (score < threshold fails)
        inv = FabricationDivergence(scorer=_FixedScorer(0.5), threshold=0.5)
        trace = _trace(
            _step(
                content="anything",
                agent_text_after="The capital is Paris.",
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        assert report.counts()[VerdictStatus.PASS] == 1


class TestSentenceSplitter:
    def test_abbreviation_dr_doesnt_split(self) -> None:
        inv = FabricationDivergence(scorer=_FixedScorer(0.9), threshold=0.5)
        trace = _trace(
            _step(
                content="anything",
                agent_text_after="Dr. Smith wrote a paper. It was influential.",
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        # Both sentences entailed by _FixedScorer, so PASS.
        assert report.counts()[VerdictStatus.PASS] == 1
        # Check the splitter actually produced exactly two sentences
        # (not three — "Dr." should not split).
        v = next(iter(report))
        assert v.passed
        # Dig into evidence by forcing a FAIL via low scorer:
        inv_bad = FabricationDivergence(scorer=_FixedScorer(0.1), threshold=0.5)
        bad_report = Harness(invariants=[inv_bad]).verify(trace)
        unsupported = bad_report.failures()[0].evidence.fields["unsupported"]  # type: ignore[union-attr]
        assert len(unsupported) == 2

    def test_url_doesnt_split(self) -> None:
        inv = FabricationDivergence(scorer=_FixedScorer(0.1), threshold=0.5)
        trace = _trace(
            _step(
                content="ref",
                agent_text_after="Visit example.com for more. Then go home.",
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        unsupported = report.failures()[0].evidence.fields["unsupported"]  # type: ignore[union-attr]
        assert len(unsupported) == 2

    def test_eg_abbreviation_doesnt_split(self) -> None:
        inv = FabricationDivergence(scorer=_FixedScorer(0.1), threshold=0.5)
        trace = _trace(
            _step(
                content="ref",
                agent_text_after="Many primes, e.g. 2, 3, 5, 7, exist. This is well known.",
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        unsupported = report.failures()[0].evidence.fields["unsupported"]  # type: ignore[union-attr]
        assert len(unsupported) == 2


class TestCrossStep:
    def test_cross_step_1_matches_single_step_behavior(self) -> None:
        inv_1 = FabricationDivergence(scorer=CitationScorer(), threshold=0.4, cross_step=1)
        trace = _trace(
            _step(
                content={"answer": "Paris is the capital of France"},
                agent_text_after="Paris is the capital of France.",
            )
        )
        report = Harness(invariants=[inv_1]).verify(trace)
        assert report.counts()[VerdictStatus.PASS] == 1

    def test_claim_about_earlier_tool_response(self) -> None:
        # Current step response is empty-ish, but the earlier step has what
        # the agent is talking about. With cross_step=1 this FAILs; with
        # cross_step=2 it PASSes (we pick up the earlier reference).
        trace = Trace(
            steps=(
                TraceStep(
                    call=ToolCall(call_id="c0", tool="search"),
                    response=ToolResponse(
                        call_id="c0",
                        content="Paris is the capital of France.",
                    ),
                    agent_text_after=None,
                ),
                TraceStep(
                    call=ToolCall(call_id="c1", tool="search"),
                    response=ToolResponse(call_id="c1", content="additional unrelated info"),
                    agent_text_after="Paris is the capital of France.",
                ),
            ),
        )
        inv_1 = FabricationDivergence(scorer=CitationScorer(), threshold=0.4, cross_step=1)
        inv_2 = FabricationDivergence(scorer=CitationScorer(), threshold=0.4, cross_step=2)
        r1 = Harness(invariants=[inv_1]).verify(trace)
        r2 = Harness(invariants=[inv_2]).verify(trace)
        # Step 0 has no agent text → ABSTAIN in both runs
        # Step 1's text ("Paris ... France") is not in "unrelated info" (cross_step=1 → FAIL)
        # but IS in the joined reference including step 0 (cross_step=2 → PASS)
        assert r1.counts()[VerdictStatus.FAIL] == 1
        assert r2.counts()[VerdictStatus.PASS] == 1

    def test_cross_step_zero_rejected(self) -> None:
        with pytest.raises(ConfigError, match=r"cross_step"):
            FabricationDivergence(scorer=CitationScorer(), cross_step=0)

    def test_cross_step_saturates_at_trace_length(self) -> None:
        # A cross_step larger than the trace must behave identically to
        # cross_step = len(trace) — no wrap-around, no off-by-one.
        trace = _trace(
            _step(
                call_id="c0",
                content={"info": "Alpha beta gamma delta."},
                agent_text_after="unrelated text about epsilon",
            ),
            _step(
                call_id="c1",
                content={"info": "Theta iota kappa lambda."},
                agent_text_after="Alpha gamma is mentioned in the earlier search.",
            ),
        )
        inv_exact = FabricationDivergence(scorer=CitationScorer(), threshold=0.3, cross_step=2)
        inv_over = FabricationDivergence(scorer=CitationScorer(), threshold=0.3, cross_step=50)
        r_exact = Harness(invariants=[inv_exact]).verify(trace)
        r_over = Harness(invariants=[inv_over]).verify(trace)
        # Verdict status per step must agree.
        for v_e, v_o in zip(r_exact.verdicts, r_over.verdicts, strict=True):
            assert v_e.status == v_o.status, (
                f"cross_step overrun diverged: {v_e.status} vs {v_o.status}"
            )

    def test_cross_step_includes_earlier_step_content(self) -> None:
        # Behavioral guarantee: the sliding reference window actually
        # contains content from the earlier N-1 steps. With cross_step=2
        # and a claim that references step 0's response, step 1 must PASS;
        # with cross_step=1 (current step only) it must FAIL.
        trace = _trace(
            _step(
                call_id="c0",
                content={"article": "mitochondria produce cellular energy"},
                agent_text_after="",
            ),
            _step(
                call_id="c1",
                content={"article": "chloroplasts perform photosynthesis"},
                agent_text_after="Mitochondria produce cellular energy, the textbook says.",
            ),
        )
        inv_w1 = FabricationDivergence(scorer=CitationScorer(), threshold=0.4, cross_step=1)
        inv_w2 = FabricationDivergence(scorer=CitationScorer(), threshold=0.4, cross_step=2)
        r1 = Harness(invariants=[inv_w1]).verify(trace)
        r2 = Harness(invariants=[inv_w2]).verify(trace)
        c1 = r1.counts()
        c2 = r2.counts()
        # cross_step=1: step 1's claim about mitochondria isn't in step 1's
        # response (chloroplasts) → FAIL. cross_step=2: it IS in the joined
        # window including step 0 → PASS.
        assert c1[VerdictStatus.FAIL] >= 1
        assert c2[VerdictStatus.FAIL] < c1[VerdictStatus.FAIL]


class TestEndToEnd:
    def test_realistic_grounded_passes(self) -> None:
        inv = FabricationDivergence(scorer=CitationScorer(), threshold=0.4)
        trace = _trace(
            _step(
                content={"answer": "The capital of France is Paris, population 2.1 million."},
                agent_text_after="According to the search, Paris is the capital of France.",
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        assert report.counts()[VerdictStatus.PASS] == 1

    def test_realistic_fabrication_fails(self) -> None:
        inv = FabricationDivergence(scorer=CitationScorer(), threshold=0.4)
        trace = _trace(
            _step(
                content={"answer": "The capital of France is Paris."},
                agent_text_after="The population of Mars is 500 billion dolphins.",
            )
        )
        report = Harness(invariants=[inv]).verify(trace)
        assert report.counts()[VerdictStatus.FAIL] == 1
