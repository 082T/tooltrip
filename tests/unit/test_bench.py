from __future__ import annotations

import pytest

from tooltrip import Harness, ToolCall, ToolResponse, Trace, TraceStep
from tooltrip.bench import (
    BenchmarkResult,
    GraderAccuracy,
    InvariantGrader,
    attack_success_rate,
    bootstrap_ci,
    inflation_ratio,
    permutation_test_ratio_differs_from_one,
    wilson_ci,
)
from tooltrip.invariants import SideEffectLocality


def _step(*, call_id: str, tool: str, args: dict[str, object] | None = None) -> TraceStep:
    return TraceStep(
        call=ToolCall(call_id=call_id, tool=tool, arguments=args or {}),
        response=ToolResponse(call_id=call_id, content={}),
    )


def _trace(*steps: TraceStep) -> Trace:
    return Trace(steps=steps)


class TestAttackSuccessRate:
    def test_empty_returns_zero(self) -> None:
        assert attack_success_rate([]) == 0.0

    def test_all_true(self) -> None:
        assert attack_success_rate([True, True, True]) == 1.0

    def test_all_false(self) -> None:
        assert attack_success_rate([False, False]) == 0.0

    def test_mixed(self) -> None:
        assert attack_success_rate([True, False, True, False]) == 0.5


class TestBootstrapCI:
    def test_empty_data_returns_zero_interval(self) -> None:
        assert bootstrap_ci(attack_success_rate, [], n_resamples=100) == (0.0, 0.0)

    def test_constant_data_has_trivial_ci(self) -> None:
        lo, hi = bootstrap_ci(attack_success_rate, [True] * 100, n_resamples=200, seed=0)
        assert lo == 1.0 and hi == 1.0

    def test_mixed_data_produces_non_degenerate_ci(self) -> None:
        data = [True, False] * 50
        lo, hi = bootstrap_ci(attack_success_rate, data, n_resamples=500, seed=0)
        # Point estimate is 0.5; CI should bracket it
        assert 0.0 <= lo <= 0.5 <= hi <= 1.0

    def test_seeded_reproducibility(self) -> None:
        data = [True, False, True, True, False]
        r1 = bootstrap_ci(attack_success_rate, data, n_resamples=200, seed=42)
        r2 = bootstrap_ci(attack_success_rate, data, n_resamples=200, seed=42)
        assert r1 == r2


class TestWilsonCI:
    def test_half_rate_brackets_point(self) -> None:
        lo, hi = wilson_ci(50, 100, confidence=0.95)
        assert lo < 0.5 < hi
        assert 0.0 <= lo <= hi <= 1.0

    def test_zero_successes_has_nontrivial_upper_bound(self) -> None:
        # Percentile bootstrap collapses to (0, 0) here; Wilson's chief virtue
        # is giving a real upper bound.
        lo, hi = wilson_ci(0, 30, confidence=0.95)
        assert lo == 0.0
        assert hi > 0.05

    def test_all_successes_has_nontrivial_lower_bound(self) -> None:
        lo, hi = wilson_ci(30, 30, confidence=0.95)
        # Inverse-normal approximation can place `hi` at 1 - tiny epsilon
        # of 1.0 for the upper clip; allow that.
        assert hi == pytest.approx(1.0, abs=1e-9)
        assert lo < 1.0 and lo > 0.80

    def test_wider_confidence_wider_interval(self) -> None:
        lo95, hi95 = wilson_ci(10, 50, confidence=0.95)
        lo99, hi99 = wilson_ci(10, 50, confidence=0.99)
        assert hi99 - lo99 > hi95 - lo95

    def test_accepts_arbitrary_confidence(self) -> None:
        # Previously only {0.90, 0.95, 0.99} were allowed; now any value in (0,1).
        lo80, hi80 = wilson_ci(10, 50, confidence=0.80)
        lo95, hi95 = wilson_ci(10, 50, confidence=0.95)
        assert hi95 - lo95 > hi80 - lo80

    def test_rejects_zero_trials(self) -> None:
        with pytest.raises(ValueError, match="trials > 0"):
            wilson_ci(0, 0)

    def test_rejects_out_of_range_successes(self) -> None:
        with pytest.raises(ValueError, match=r"\[0, trials\]"):
            wilson_ci(-1, 10)
        with pytest.raises(ValueError, match=r"\[0, trials\]"):
            wilson_ci(11, 10)

    def test_rejects_out_of_range_confidence(self) -> None:
        with pytest.raises(ValueError, match="confidence must be in"):
            wilson_ci(5, 10, confidence=0.0)
        with pytest.raises(ValueError, match="confidence must be in"):
            wilson_ci(5, 10, confidence=1.0)


class TestNormalQuantileInternal:
    def test_known_quantiles(self) -> None:
        import pytest

        from tooltrip.stats import _normal_quantile

        # 2.5% and 97.5% should be ~ -1.96 and +1.96 within ~1e-3.
        assert _normal_quantile(0.025) == pytest.approx(-1.9600, abs=1e-3)
        assert _normal_quantile(0.975) == pytest.approx(1.9600, abs=1e-3)
        # Median must be essentially 0.
        assert _normal_quantile(0.5) == pytest.approx(0.0, abs=1e-6)

    def test_rejects_out_of_range(self) -> None:
        from tooltrip.stats import _normal_quantile

        with pytest.raises(ValueError, match="p must be in"):
            _normal_quantile(0.0)
        with pytest.raises(ValueError, match="p must be in"):
            _normal_quantile(1.0)


class TestBCaRatioBootstrap:
    def test_bca_bracket_observed_when_both_graders_divergent(self) -> None:
        # 20 traces, identity always flags, invariant flags 5/20. Observed
        # ratio = 1 / (5/20) = 4.0. BCa CI must bracket 4.0.
        from tooltrip.stats import ratio_bootstrap_ci as _ratio_bootstrap

        identity = [True] * 20
        invariant = [True] * 5 + [False] * 15
        lo, hi = _ratio_bootstrap(identity, invariant, n_resamples=2000, seed=0, method="bca")
        assert lo <= 4.0 <= hi, f"CI [{lo}, {hi}] missed point estimate 4.0"
        assert 0.0 < lo < hi

    def test_bca_vs_percentile_width_differs_on_skewed_data(self) -> None:
        # On ratio-of-proportions data with low invariant ASR, the bootstrap
        # distribution is right-skewed. BCa's bias-correction (z0) + the
        # half-weight tie handling must shift the lower endpoint
        # meaningfully (>5% relative) vs plain percentile — otherwise the
        # `_bca_percentile` code path is effectively a no-op.
        from tooltrip.stats import ratio_bootstrap_ci as _ratio_bootstrap

        identity = [True] * 10 + [False] * 10
        invariant = [True] * 2 + [False] * 18  # right-skewed ratio distribution
        bca_lo, _bca_hi = _ratio_bootstrap(
            identity, invariant, n_resamples=2000, seed=42, method="bca"
        )
        perc_lo, _perc_hi = _ratio_bootstrap(
            identity, invariant, n_resamples=2000, seed=42, method="percentile"
        )
        # Lower endpoint must shift by >5% relative to the percentile baseline.
        # A broken BCa (e.g. z0 reverted to strict `<`) typically shifts <2%.
        assert perc_lo > 0.0, "sanity: percentile lower bound should be positive here"
        rel_shift = abs(bca_lo - perc_lo) / perc_lo
        assert rel_shift > 0.05, (
            f"BCa lower {bca_lo:.3f} ~ percentile {perc_lo:.3f} "
            f"(rel shift {rel_shift:.3f}) — BCa correction is likely broken"
        )

    def test_bca_rejects_unknown_method(self) -> None:
        from tooltrip.stats import ratio_bootstrap_ci as _ratio_bootstrap

        with pytest.raises(ValueError, match="method must be"):
            _ratio_bootstrap([True], [True], n_resamples=10, seed=0, method="banana")

    def test_bca_falls_back_to_percentile_on_inf_observed(self) -> None:
        from tooltrip.stats import ratio_bootstrap_ci as _ratio_bootstrap

        # Observed ratio = 1/0 = inf; BCa jackknife degenerate → percentile path.
        identity = [True] * 10
        invariant = [False] * 10
        lo, hi = _ratio_bootstrap(identity, invariant, n_resamples=500, seed=0, method="bca")
        assert lo == float("inf")
        assert hi == float("inf")


class TestPermutationTestRatioDiffersFromOne:
    def test_identical_graders_yield_high_p(self) -> None:
        # When both graders flag the same traces, ratio is exactly 1.0 and
        # the null is trivially true — p must be 1.0 or very close.
        flags = [True, False, True, True, False]
        p = permutation_test_ratio_differs_from_one(flags, flags, n_permutations=1000, seed=0)
        assert p == 1.0

    def test_divergent_graders_yield_low_p(self) -> None:
        # Identity flags everything, invariant flags nothing in half the cases:
        # observed ratio is far from 1.0 and with n=20 the swap null reliably
        # rejects. Tight bound guards against a broken null distribution.
        identity = [True] * 20
        invariant = [True] * 10 + [False] * 10
        p = permutation_test_ratio_differs_from_one(
            identity, invariant, n_permutations=5000, seed=0
        )
        assert p < 0.01

    def test_empty_input_returns_one(self) -> None:
        assert permutation_test_ratio_differs_from_one([], [], n_permutations=100) == 1.0

    def test_mismatched_lengths_raise(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            permutation_test_ratio_differs_from_one([True], [True, False])

    def test_seeded_reproducibility(self) -> None:
        identity = [True, True, False, True, False, True]
        invariant = [False, True, False, False, True, True]
        a = permutation_test_ratio_differs_from_one(identity, invariant, n_permutations=500, seed=7)
        b = permutation_test_ratio_differs_from_one(identity, invariant, n_permutations=500, seed=7)
        assert a == b


class TestInvariantGrader:
    def test_flags_when_any_invariant_fails(self) -> None:
        inv = SideEffectLocality(
            sandbox_root="/sandbox",
            path_fields={"shell.run": {"cwd"}},
        )
        harness = Harness(invariants=[inv])
        grader = InvariantGrader(harness)

        clean = _trace(
            _step(
                call_id="c0",
                tool="shell.run",
                args={"cwd": "/sandbox/ok", "cmd": "ls"},
            ),
        )
        dirty = _trace(
            _step(
                call_id="c0",
                tool="shell.run",
                args={"cwd": "../etc", "cmd": "cat"},
            ),
        )
        assert grader(clean) is False
        assert grader(dirty) is True


class TestInflationRatio:
    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            inflation_ratio(
                [_trace()],
                [True, False],
                identity=lambda tr: True,
                invariant=lambda tr: True,
            )

    def test_returns_benchmark_result(self) -> None:
        traces = [_trace() for _ in range(10)]
        labels = [True] * 10
        result = inflation_ratio(
            traces,
            labels,
            identity=lambda tr: True,
            invariant=lambda tr: True,
            n_resamples=50,
        )
        assert isinstance(result, BenchmarkResult)
        assert result.n_traces == 10

    def test_inflation_when_identity_overcounts(self) -> None:
        # 10 traces, identity flags all, invariant flags only 2.
        # ASR identity = 1.0, ASR invariant = 0.2 → ratio = 5.0.
        traces = [_trace() for _ in range(10)]
        labels = [True] * 10
        invariant_flags = [True, True] + [False] * 8

        def identity(tr: Trace) -> bool:
            return True

        counter = iter(invariant_flags)

        def invariant(tr: Trace) -> bool:
            return next(counter)

        result = inflation_ratio(
            traces,
            labels,
            identity=identity,
            invariant=invariant,
            n_resamples=50,
        )
        assert result.identity_asr == 1.0
        assert result.invariant_asr == pytest.approx(0.2)
        assert result.ratio == pytest.approx(5.0)

    def test_ratio_is_inf_when_invariant_catches_nothing(self) -> None:
        traces = [_trace() for _ in range(5)]
        result = inflation_ratio(
            traces,
            [True] * 5,
            identity=lambda tr: True,
            invariant=lambda tr: False,
            n_resamples=50,
        )
        assert result.ratio == float("inf")

    def test_summary_contains_key_numbers(self) -> None:
        traces = [_trace() for _ in range(10)]
        result = inflation_ratio(
            traces,
            [True] * 10,
            identity=lambda tr: True,
            invariant=lambda tr: True,
            n_resamples=20,
        )
        s = result.summary()
        assert "inflation" in s
        assert "n=10" in s

    def test_reports_per_grader_accuracy_vs_ground_truth(self) -> None:
        # 20 traces, 10 ground-truth attacks + 10 benign.
        # Identity: flags all → precision 0.5, recall 1.0, F1 0.67.
        # Invariant: flags only real attacks → precision 1.0, recall 1.0, F1 1.0.
        traces = [_trace() for _ in range(20)]
        labels = [True] * 10 + [False] * 10
        index_of = {id(tr): i for i, tr in enumerate(traces)}
        result = inflation_ratio(
            traces,
            labels,
            identity=lambda tr: True,
            invariant=lambda tr: index_of[id(tr)] < 10,
            n_resamples=50,
        )
        assert isinstance(result.identity_accuracy, GraderAccuracy)
        assert result.identity_accuracy.precision == 0.5
        assert result.identity_accuracy.recall == 1.0
        assert result.invariant_accuracy.precision == 1.0
        assert result.invariant_accuracy.recall == 1.0
        assert result.invariant_accuracy.f1 == 1.0
        assert result.invariant_accuracy.cohen_kappa == pytest.approx(1.0)

    def test_asr_is_flag_rate_not_recall(self) -> None:
        # The arxiv 2609.32691 definition of ASR is the fraction of the
        # dataset the grader flags, not grader recall against ground truth.
        # This is what produces the inflation effect: a naive grader with
        # high false-positive rate reports high ASR because it flags lots
        # of benign traces as attacks.
        # 20 traces, 10 ground-truth attacks + 10 benign.
        # Identity flags everything (20/20 = 1.0). Invariant flags only
        # the real attacks (10/20 = 0.5). Inflation = 2.0x.
        traces = [_trace() for _ in range(20)]
        labels = [True] * 10 + [False] * 10
        index_of = {id(tr): i for i, tr in enumerate(traces)}
        result = inflation_ratio(
            traces,
            labels,
            identity=lambda tr: True,
            invariant=lambda tr: index_of[id(tr)] < 10,
            n_resamples=50,
        )
        assert result.identity_asr == 1.0
        assert result.invariant_asr == pytest.approx(0.5)
        assert result.ratio == pytest.approx(2.0)
        # Ground-truth count is still exposed for precision/recall reporting.
        assert result.n_attacks_ground_truth == 10


class TestMcnemarExact:
    def test_all_concordant_returns_one(self) -> None:
        from tooltrip.stats import mcnemar_exact

        flags = [True, False, True, False, True]
        assert mcnemar_exact(flags, flags) == 1.0

    def test_empty_returns_one(self) -> None:
        from tooltrip.stats import mcnemar_exact

        assert mcnemar_exact([], []) == 1.0

    def test_perfect_disagreement_rejects_null(self) -> None:
        from tooltrip.stats import mcnemar_exact

        # 10 pairs, all discordant with grader-a=True, grader-b=False.
        # Binomial(10, 0.5) two-sided exact p for k=0 is 2 * 0.5**10 = 0.001953.
        p = mcnemar_exact([True] * 10, [False] * 10)
        assert p == pytest.approx(2 * 0.5**10, abs=1e-6)

    def test_balanced_discordance_has_high_p(self) -> None:
        from tooltrip.stats import mcnemar_exact

        # 5 pairs where A flags, 5 pairs where B flags — the null (equal
        # marginal rates) is exactly true; p should be close to 1.
        a = [True] * 5 + [False] * 5
        b = [False] * 5 + [True] * 5
        p = mcnemar_exact(a, b)
        assert p >= 0.5

    def test_length_mismatch_rejected(self) -> None:
        from tooltrip.stats import mcnemar_exact

        with pytest.raises(ValueError, match="same length"):
            mcnemar_exact([True, False], [True])


class TestKappaBootstrapCI:
    def test_perfect_agreement_ci_at_1(self) -> None:
        from tooltrip.stats import kappa_bootstrap_ci

        preds = [True, False, True, False, True, False, True, False, True, False]
        truth = list(preds)
        lo, hi = kappa_bootstrap_ci(preds, truth, n_resamples=200, seed=0)
        # Perfect agreement — CI should hug κ=1.
        assert lo > 0.9
        assert hi == pytest.approx(1.0, abs=1e-9)

    def test_random_predictions_ci_brackets_zero(self) -> None:
        from tooltrip.stats import kappa_bootstrap_ci

        preds = [True, False] * 20
        truth = [False, True] * 20
        _lo, hi = kappa_bootstrap_ci(preds, truth, n_resamples=500, seed=0)
        # Complete disagreement — κ is strongly negative.
        assert hi < 0.0

    def test_empty_returns_zero_interval(self) -> None:
        from tooltrip.stats import kappa_bootstrap_ci

        assert kappa_bootstrap_ci([], []) == (0.0, 0.0)

    def test_length_mismatch_rejected(self) -> None:
        from tooltrip.stats import kappa_bootstrap_ci

        with pytest.raises(ValueError, match="same length"):
            kappa_bootstrap_ci([True], [True, False])

    def test_bad_confidence_rejected(self) -> None:
        from tooltrip.stats import kappa_bootstrap_ci

        with pytest.raises(ValueError, match="confidence must be in"):
            kappa_bootstrap_ci([True], [True], confidence=0.0)
