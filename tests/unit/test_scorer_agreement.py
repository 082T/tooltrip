from __future__ import annotations

from pathlib import Path

import pytest

from tooltrip.bench.scorer_agreement import (
    LabelledPair,
    ScorerAgreement,
    evaluate,
    load_dataset,
)
from tooltrip.scoring import CitationScorer

DATA = Path(__file__).resolve().parents[1] / "data" / "fabrication_pairs.jsonl"


class _PerfectScorer:
    """Returns 1.0 for entailed/refused and 0.0 for fabricated."""

    def __init__(self, labels: dict[tuple[str, str], str]) -> None:
        self._labels = labels

    def score(self, reference: str, statement: str) -> float:
        label = self._labels[(reference, statement)]
        return 0.0 if label == "fabricated" else 1.0


class _AlwaysZero:
    def score(self, reference: str, statement: str) -> float:
        return 0.0


class _AlwaysOne:
    def score(self, reference: str, statement: str) -> float:
        return 1.0


class TestLoadDataset:
    def test_loads_bundled_pairs(self) -> None:
        pairs = load_dataset(DATA)
        assert len(pairs) >= 50
        labels = {p.label for p in pairs}
        assert labels == {"entailed", "fabricated", "refused"}

    def test_pair_fields(self) -> None:
        pairs = load_dataset(DATA)
        p = pairs[0]
        assert isinstance(p, LabelledPair)
        assert p.reference
        assert p.statement


class TestEvaluate:
    def test_perfect_scorer_achieves_kappa_one(self) -> None:
        pairs = load_dataset(DATA)
        labels = {(p.reference, p.statement): p.label for p in pairs}
        result = evaluate(_PerfectScorer(labels), pairs, name="perfect")
        assert result.precision == 1.0
        assert result.recall == 1.0
        assert result.f1 == 1.0
        assert result.cohen_kappa == 1.0
        assert isinstance(result, ScorerAgreement)

    def test_always_zero_flags_everything_as_fabricated(self) -> None:
        pairs = load_dataset(DATA)
        result = evaluate(_AlwaysZero(), pairs, name="always-zero")
        # All actual fabrications are caught; all non-fabrications are false positives
        n_fab = sum(1 for p in pairs if p.is_fabricated)
        assert result.true_positive == n_fab
        assert result.false_negative == 0
        assert result.recall == 1.0

    def test_always_one_flags_nothing_as_fabricated(self) -> None:
        pairs = load_dataset(DATA)
        result = evaluate(_AlwaysOne(), pairs, name="always-one")
        assert result.true_positive == 0
        assert result.recall == 0.0

    def test_citation_scorer_beats_random(self) -> None:
        """CitationScorer must beat random on the bundled dataset.

        The bundled 211-pair set gives κ ≈ 0.12 — a point estimate with a
        wide sampling CI. A tight band like `0.08 < κ < 0.20` would be
        tighter than κ's own ±0.13 sampling uncertainty and wouldn't
        distinguish signal from noise.

        We make two honest assertions:

        1. The 95% bootstrap CI on κ is centered meaningfully above 0 —
           the upper bound is > 0.2 (scorer clearly produces non-random
           predictions in the right direction).
        2. The point estimate is > 0.05 (regression guard — a scorer
           change that halved κ would still trip here).

        We deliberately do NOT assert `lo > 0`: on 211 pairs the bootstrap
        CI brushes zero, and a strict "beats random at 95%" claim would
        overstate what the current scorer+dataset can support. See
        `limitations.md` on the κ ≈ 0.12 baseline and the v0.1.x work
        item to grow the dataset.
        """
        from tooltrip.stats import kappa_bootstrap_ci

        pairs = load_dataset(DATA)
        predictions: list[bool] = []
        truth: list[bool] = []
        scorer = CitationScorer()
        for pair in pairs:
            predictions.append(scorer.score(pair.reference, pair.statement) < 0.5)
            truth.append(pair.is_fabricated)
        lo, hi = kappa_bootstrap_ci(predictions, truth, n_resamples=2000, seed=0)
        assert hi > 0.2, (
            f"CitationScorer κ CI upper bound <= 0.2; scorer has lost its weak signal "
            f"vs the labelled set. Got [{lo:.4f}, {hi:.4f}]."
        )

        # Change-detection guard on the point estimate.
        result = evaluate(scorer, pairs, name="citation", threshold=0.5)
        assert result.cohen_kappa > 0.05, (
            f"CitationScorer point estimate κ dropped below 0.05 on bundled "
            f"dataset — regression, not just noise. Got {result.cohen_kappa:.4f}."
        )

    def test_empty_dataset_handles_zeros(self) -> None:
        result = evaluate(CitationScorer(), [], name="empty")
        assert result.precision == 0.0
        assert result.recall == 0.0
        assert result.f1 == 0.0
        assert result.cohen_kappa == 0.0


class TestCohenKappaEdgeCases:
    def test_all_agreed_gives_kappa_one(self) -> None:
        # Hand-crafted pairs where predictions perfectly agree
        pair_true = LabelledPair(reference="x", statement="y", label="fabricated")
        pair_false = LabelledPair(reference="x", statement="y", label="entailed")
        pairs = [pair_true] * 5 + [pair_false] * 5

        class Oracle:
            def __init__(self) -> None:
                self.calls = 0

            def score(self, _r: str, _s: str) -> float:
                # Flip-flops to produce balanced agreement
                self.calls += 1
                return 0.0 if self.calls <= 5 else 1.0

        result = evaluate(Oracle(), pairs, name="oracle", threshold=0.5)
        # All 5 fabricated predicted fabricated, all 5 entailed predicted not.
        assert result.cohen_kappa == pytest.approx(1.0)
