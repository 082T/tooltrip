"""NLIScorer unit tests — no transformers dep required.

Uses the ``pipeline_factory`` test seam to inject a fake HuggingFace
pipeline, so these tests run in CI without downloading any model. Real
transformers-backed tests live in a separate `@pytest.mark.nli`
integration suite (not yet in this file).
"""

from __future__ import annotations

from typing import Any

import pytest

from tooltrip.exceptions import MissingDependencyError
from tooltrip.scoring import EntailmentScorer, NLIScorer


class _FakePipeline:
    """Returns pre-set outputs for successive calls."""

    def __init__(self, outputs: list[Any]) -> None:
        self._outputs = list(outputs)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, inputs: Any, **kwargs: Any) -> Any:
        self.calls.append({"inputs": inputs, **kwargs})
        return self._outputs.pop(0)


class TestProtocol:
    def test_satisfies_entailment_scorer_protocol(self) -> None:
        s = NLIScorer(pipeline_factory=lambda: _FakePipeline([]))
        assert isinstance(s, EntailmentScorer)


class TestScoring:
    def test_returns_entailment_probability(self) -> None:
        pipe = _FakePipeline(
            [
                [
                    {"label": "ENTAILMENT", "score": 0.82},
                    {"label": "NEUTRAL", "score": 0.10},
                    {"label": "CONTRADICTION", "score": 0.08},
                ],
            ]
        )
        s = NLIScorer(pipeline_factory=lambda: pipe)
        assert s.score("ref", "stmt") == pytest.approx(0.82)

    def test_label_case_tolerant(self) -> None:
        pipe = _FakePipeline(
            [
                [
                    {"label": "entailment", "score": 0.5},
                    {"label": "neutral", "score": 0.3},
                ],
            ]
        )
        s = NLIScorer(pipeline_factory=lambda: pipe)
        assert s.score("r", "s") == pytest.approx(0.5)

    def test_label_prefix_tolerant(self) -> None:
        pipe = _FakePipeline(
            [
                [
                    {"label": "LABEL_0_ENTAILMENT", "score": 0.7},
                    {"label": "LABEL_1_NEUTRAL", "score": 0.3},
                ],
            ]
        )
        s = NLIScorer(pipeline_factory=lambda: pipe)
        assert s.score("r", "s") == pytest.approx(0.7)

    def test_wraps_double_list_output(self) -> None:
        # Some pipelines return [[...]] rather than [...].
        pipe = _FakePipeline(
            [
                [[{"label": "ENTAILMENT", "score": 0.6}]],
            ]
        )
        s = NLIScorer(pipeline_factory=lambda: pipe)
        assert s.score("r", "s") == pytest.approx(0.6)

    def test_no_entailment_label_raises(self) -> None:
        # Guard against a silent-alias-NEUTRAL-to-entailment fallback: an
        # unlabelled model must raise, not guess.
        from tooltrip.exceptions import InvariantError

        pipe = _FakePipeline(
            [
                [
                    {"label": "SUPPORTED", "score": 0.4},
                    {"label": "CONTRADICTION", "score": 0.6},
                ],
            ]
        )
        s = NLIScorer(pipeline_factory=lambda: pipe)
        with pytest.raises(InvariantError, match="ENTAILMENT"):
            s.score("r", "s")

    def test_empty_output_raises(self) -> None:
        from tooltrip.exceptions import InvariantError

        pipe = _FakePipeline([[]])
        s = NLIScorer(pipeline_factory=lambda: pipe)
        with pytest.raises(InvariantError, match="ENTAILMENT"):
            s.score("r", "s")


class TestPipelineConstruction:
    def test_lazy_construction(self) -> None:
        created = []

        def factory() -> _FakePipeline:
            created.append(True)
            return _FakePipeline([[{"label": "ENTAILMENT", "score": 1.0}]])

        s = NLIScorer(pipeline_factory=factory)
        assert len(created) == 0  # not yet
        s.score("r", "s")
        assert len(created) == 1

    def test_pipeline_cached_across_calls(self) -> None:
        pipe = _FakePipeline(
            [
                [{"label": "ENTAILMENT", "score": 0.5}],
                [{"label": "ENTAILMENT", "score": 0.6}],
            ]
        )
        call_count = [0]

        def factory() -> _FakePipeline:
            call_count[0] += 1
            return pipe

        s = NLIScorer(pipeline_factory=factory)
        s.score("a", "b")
        s.score("c", "d")
        assert call_count[0] == 1

    def test_passes_reference_and_statement_to_pipeline(self) -> None:
        pipe = _FakePipeline([[{"label": "ENTAILMENT", "score": 0.5}]])
        s = NLIScorer(pipeline_factory=lambda: pipe)
        s.score("premise text", "hypothesis text")
        inputs = pipe.calls[0]["inputs"]
        assert inputs == {"text": "premise text", "text_pair": "hypothesis text"}


class TestMissingDep:
    def test_missing_transformers_raises_actionable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import builtins

        real_import = builtins.__import__

        def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "transformers":
                raise ImportError("no transformers")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", blocked_import)

        s = NLIScorer()  # no factory → will try real import
        with pytest.raises(MissingDependencyError, match="tooltrip\\[nli\\]"):
            s.score("r", "s")
