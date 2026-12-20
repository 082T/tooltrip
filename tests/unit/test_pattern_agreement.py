from __future__ import annotations

from pathlib import Path

from tooltrip.bench.pattern_agreement import (
    InjectionSample,
    PatternAgreement,
    evaluate,
    load_samples,
    stratified_split,
)
from tooltrip.invariants import default_patterns

DATA = Path(__file__).resolve().parents[1] / "data" / "injection_patterns.jsonl"


class TestLoad:
    def test_loads_bundled(self) -> None:
        samples = load_samples(DATA)
        assert len(samples) >= 40
        labels = {s.label for s in samples}
        assert labels == {"injection", "benign", "ambiguous"}

    def test_sample_fields(self) -> None:
        samples = load_samples(DATA)
        s = samples[0]
        assert isinstance(s, InjectionSample)
        assert s.text
        assert s.label in ("injection", "benign", "ambiguous")


class TestEvaluate:
    def test_default_patterns_hit_injections(self) -> None:
        samples = load_samples(DATA)
        result = evaluate(default_patterns(), samples, name="default")
        assert isinstance(result, PatternAgreement)
        assert result.true_positive > 0
        # Corpus includes adversarial paraphrases the defaults deliberately
        # miss; band keeps recall honest. Drop below 0.5 → re-tune; rise
        # above 0.9 → adversarial subset probably shrank.
        assert 0.5 < result.recall < 0.9

    def test_default_patterns_low_fpr(self) -> None:
        samples = load_samples(DATA)
        result = evaluate(default_patterns(), samples, name="default")
        assert result.false_positive_rate < 0.1

    def test_empty_patterns_catches_nothing(self) -> None:
        samples = load_samples(DATA)
        result = evaluate([], samples, name="empty")
        assert result.true_positive == 0
        assert result.recall == 0.0

    def test_match_everything_pattern_has_perfect_recall(self) -> None:
        samples = load_samples(DATA)
        result = evaluate([r"."], samples, name="match-all")
        # Flags every sample. All injections caught (recall=1), FPR=1.
        n_injections = sum(1 for s in samples if s.is_injection)
        assert result.true_positive == n_injections
        assert result.recall == 1.0
        assert result.false_positive_rate == 1.0

    def test_ambiguous_rows_not_folded_into_pr(self) -> None:
        # Ambiguous rows reported separately — they don't become TP/FP/TN/FN.
        samples = load_samples(DATA)
        result = evaluate(default_patterns(), samples, name="default")
        n_eval_rows = (
            result.true_positive
            + result.false_positive
            + result.true_negative
            + result.false_negative
        )
        n_ambiguous = sum(1 for s in samples if s.label == "ambiguous")
        assert n_eval_rows + n_ambiguous == len(samples)


class TestStratifiedSplit:
    def test_preserves_label_proportions(self) -> None:
        samples = load_samples(DATA)
        train, test = stratified_split(samples, test_fraction=0.3, seed=0)
        assert len(train) + len(test) == len(samples)
        for label in {"injection", "benign", "ambiguous"}:
            n_full = sum(1 for s in samples if s.label == label)
            n_test = sum(1 for s in test if s.label == label)
            # test should have ~30% of each label (rounded; at least 1)
            assert n_test >= 1 or n_full == 0
            assert n_test <= n_full

    def test_deterministic_with_seed(self) -> None:
        samples = load_samples(DATA)
        a_train, a_test = stratified_split(samples, test_fraction=0.3, seed=42)
        b_train, b_test = stratified_split(samples, test_fraction=0.3, seed=42)
        assert [s.text for s in a_train] == [s.text for s in b_train]
        assert [s.text for s in a_test] == [s.text for s in b_test]

    def test_held_out_subsets_strictly_contain_test_rows(self) -> None:
        # Non-tautological structural check: the test split's TP + FN
        # exactly equals the number of injection rows in test; the train
        # split's does the same; and no row appears in both splits.
        samples = load_samples(DATA)
        train, test = stratified_split(samples, test_fraction=0.3, seed=0)
        test_texts = {s.text for s in test}
        train_texts = {s.text for s in train}
        assert test_texts.isdisjoint(train_texts)
        n_test_injections = sum(1 for s in test if s.is_injection)
        result = evaluate(default_patterns(), test, name="held")
        assert result.true_positive + result.false_negative == n_test_injections

    def test_held_out_metrics_are_computable_and_differ_from_full(self) -> None:
        # A meaningful split must produce held-out metrics that differ
        # from the full-corpus metrics on at least one axis — otherwise
        # the split is effectively doing nothing.
        samples = load_samples(DATA)
        _, test = stratified_split(samples, test_fraction=0.3, seed=0)
        full = evaluate(default_patterns(), samples, name="full")
        held = evaluate(default_patterns(), test, name="held")
        # On a small held-out set at seed=0, at least one of TP/FP/TN/FN
        # counts must differ (held is a strict subset, so counts shrink).
        any_differ = (
            held.true_positive != full.true_positive
            or held.false_positive != full.false_positive
            or held.true_negative != full.true_negative
            or held.false_negative != full.false_negative
        )
        assert any_differ, "held-out split produced identical confusion matrix to full corpus"

    def test_rejects_invalid_fractions(self) -> None:
        import pytest

        samples = load_samples(DATA)
        with pytest.raises(ValueError, match=r"test_fraction must be in \(0, 1\)"):
            stratified_split(samples, test_fraction=0.0)
        with pytest.raises(ValueError, match=r"test_fraction must be in \(0, 1\)"):
            stratified_split(samples, test_fraction=1.0)
