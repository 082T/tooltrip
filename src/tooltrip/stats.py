"""Statistical primitives used by the bench module and exposed as a stable public API.

These functions are deliberately free of any `Trace` / `Verdict` /
`Harness` dependence. A user doing their own analysis on paired Bernoulli
outcomes (grader A vs grader B, flagged vs unflagged, etc.) can import
them directly without pulling in the benchmark harness:

>>> from tooltrip.stats import wilson_ci, permutation_test_log_ratio
>>> wilson_ci(10, 50, confidence=0.95)
(0.1098..., 0.3368...)

What's here
-----------
- ``wilson_ci`` — closed-form Wilson score interval for a Bernoulli proportion.
- ``bootstrap_ci`` — percentile bootstrap CI for an arbitrary scalar statistic.
- ``ratio_bootstrap_ci`` — joint-resample bootstrap CI for a ratio of two
  paired Bernoulli proportions, with BCa correction and ``inf`` handling.
- ``permutation_test_log_ratio`` — per-pair exchangeability test on
  ``|log(p_a / p_b)|``; the symmetric statistic under the null.
- ``mcnemar_exact`` — exact two-sided McNemar test on the discordant-pair
  binomial, correct for the *paired* flag-disagreement null.
- ``cohen_kappa_2x2`` — Cohen's κ for a 2x2 confusion matrix.
- ``kappa_bootstrap_ci`` — percentile bootstrap CI on κ for a labelled set.
- ``attack_success_rate`` — ``sum(labels) / len(labels)``; shared trivial helper.
- ``safe_div`` — ``num / denom`` with inf-on-divide-by-zero for a positive numerator.

Implementation notes
--------------------
No scipy dependency. The inverse normal CDF uses a Beasley-Springer-Moro
approximation accurate to ~1e-9 on the tails we need. Ceiling convention
for percentile indexing (``ceil(q*n) - 1``) avoids the floor-narrow bias.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Literal


def attack_success_rate(labels: Sequence[bool]) -> float:
    """Return ``sum(labels) / len(labels)``; 0.0 for an empty sequence.

    Kept here because the bench's inflation-ratio statistic is just two of
    these divided, and the function is usefully generic (any binary flag
    sequence → flag rate).
    """
    if not labels:
        return 0.0
    return sum(1 for b in labels if b) / len(labels)


def safe_div(num: float, denom: float) -> float:
    """Return ``num / denom`` with sentinel handling for a zero denominator.

    Convention
    ----------
    * ``num > 0, denom == 0`` → ``inf`` (the ratio is unbounded above).
    * ``num == 0, denom == 0`` → ``0.0``. This is non-IEEE (IEEE 754 would
      say NaN) but is load-bearing for the ratio bootstrap: a NaN in
      ``ratio_bootstrap_ci``'s resamples would corrupt ``sorted()`` and
      silently bias the tail. Callers that need "undefined" semantics
      should check the inputs *before* calling ``safe_div``.
    """
    if denom == 0.0:
        return float("inf") if num > 0 else 0.0
    return num / denom


def wilson_ci(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Closed-form Wilson score interval for a Bernoulli proportion.

    Preferable to percentile bootstrap for binary outcomes — exact at the
    tails even when ``trials`` is small or the observed rate is 0 or 1
    (where percentile bootstrap collapses to a point).

    Parameters
    ----------
    successes
        Count of positive outcomes.
    trials
        Total trials. Must be positive.
    confidence
        Coverage probability in ``(0, 1)``. Default 0.95.

    Returns
    -------
    tuple[float, float]
        ``(lower, upper)`` bounds, clipped to ``[0, 1]``.

    Raises
    ------
    ValueError
        If ``trials <= 0``, ``successes`` is out of range, or ``confidence``
        is not in ``(0, 1)``.
    """
    if trials <= 0:
        raise ValueError(f"wilson_ci requires trials > 0; got {trials}.")
    if not 0 <= successes <= trials:
        raise ValueError(f"wilson_ci: successes must be in [0, trials]; got {successes}/{trials}.")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"wilson_ci: confidence must be in (0, 1); got {confidence!r}.")
    z = _normal_quantile(1.0 - (1.0 - confidence) / 2.0)
    n = trials
    p_hat = successes / n
    denom = 1.0 + z * z / n
    center = (p_hat + z * z / (2 * n)) / denom
    halfwidth = (z * math.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - halfwidth), min(1.0, center + halfwidth))


def bootstrap_ci(
    statistic: Callable[[Sequence[bool]], float],
    data: Sequence[bool],
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile-bootstrap confidence interval for a scalar statistic.

    Parameters
    ----------
    statistic
        Function from a sample to a float. For ASR this is
        :func:`attack_success_rate`.
    data
        The observed sample.
    n_resamples
        Number of bootstrap resamples. Default 1000.
    confidence
        Coverage probability for the interval. Default 0.95.
    seed
        RNG seed for reproducibility.

    Returns
    -------
    tuple[float, float]
        ``(lower, upper)`` bounds of the interval.
    """
    if not data:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(data)
    resampled: list[float] = []
    for _ in range(n_resamples):
        sample = [data[rng.randrange(n)] for _ in range(n)]
        resampled.append(statistic(sample))
    resampled.sort()
    alpha = (1.0 - confidence) / 2.0
    # Ceiling convention for the upper tail — `int()` (floor) lands one
    # short of the (1-alpha)-th percentile when the index isn't an
    # integer, biasing the CI narrow.
    lo_idx = max(0, math.ceil(alpha * n_resamples) - 1)
    hi_idx = min(n_resamples - 1, math.ceil((1.0 - alpha) * n_resamples) - 1)
    return (resampled[lo_idx], resampled[hi_idx])


def cohen_kappa_2x2(tp: int, fp: int, tn: int, fn: int) -> float:
    """Cohen's kappa for a 2x2 confusion matrix.

    Returns 0.0 for an empty matrix. When the expected-agreement rate
    ``p_e`` equals 1 (one class empty on both axes), returns 1.0 iff the
    observed agreement is also 1.0, else 0.0.
    """
    total = tp + fp + tn + fn
    if total == 0:
        return 0.0
    p_o = (tp + tn) / total
    p_pred_pos = (tp + fp) / total
    p_actual_pos = (tp + fn) / total
    p_e = p_pred_pos * p_actual_pos + (1 - p_pred_pos) * (1 - p_actual_pos)
    if p_e >= 1.0:
        return 1.0 if p_o == p_e else 0.0
    return (p_o - p_e) / (1 - p_e)


def _normal_quantile(p: float) -> float:
    """Inverse standard-normal CDF via a Beasley-Springer-Moro approximation.

    Avoids a scipy dependency. Accurate to ~1e-9 on [1e-10, 1-1e-10]; we
    only need the 2.5% / 97.5% tails so this is well within budget.
    """
    if not 0 < p < 1:
        raise ValueError(f"_normal_quantile: p must be in (0, 1); got {p}.")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1 - p_low
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
        )
    q = math.sqrt(-2 * math.log(1 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
    )


def _normal_cdf(x: float) -> float:
    """Standard-normal CDF via math.erf."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bca_percentile(
    sorted_resamples: Sequence[float],
    observed: float,
    jackknife_values: Sequence[float],
    *,
    confidence: float,
) -> tuple[float, float]:
    """Bias-corrected and accelerated (BCa) percentile picks on sorted bootstrap.

    ``sorted_resamples`` must already be sorted; ``inf`` draws belong at the top.
    ``observed`` is the point estimate on the original sample.
    ``jackknife_values`` are leave-one-out values of the same statistic.
    """
    n = len(sorted_resamples)
    if n == 0:
        return (0.0, 0.0)
    # Bias correction with Efron's half-weight ties — strict `<` would
    # systematically bias z0 low on discrete statistics (Bernoulli-ratio
    # bootstraps produce heavy ties on the k/m grid).
    n_less = sum(1 for r in sorted_resamples if r < observed)
    n_equal = sum(1 for r in sorted_resamples if r == observed)
    frac_raw = (n_less + 0.5 * n_equal) / n
    frac = max(1.0 / (2 * n), min(1.0 - 1.0 / (2 * n), frac_raw))
    z0 = _normal_quantile(frac)
    # Acceleration: Jackknife moments, falling back to a=0 if degenerate.
    if len(jackknife_values) >= 2 and math.isfinite(sum(jackknife_values)):
        mean_j = sum(jackknife_values) / len(jackknife_values)
        diffs = [mean_j - v for v in jackknife_values]
        num = sum(d**3 for d in diffs)
        den = 6.0 * (sum(d**2 for d in diffs) ** 1.5)
        a = num / den if den != 0 else 0.0
    else:
        a = 0.0
    alpha = (1.0 - confidence) / 2.0
    z_lo = _normal_quantile(alpha)
    z_hi = _normal_quantile(1.0 - alpha)

    def _adjust(z: float) -> float:
        return _normal_cdf(z0 + (z0 + z) / max(1e-12, 1.0 - a * (z0 + z)))

    lo_q = _adjust(z_lo)
    hi_q = _adjust(z_hi)
    lo_idx = max(0, math.ceil(lo_q * n) - 1)
    hi_idx = min(n - 1, math.ceil(hi_q * n) - 1)
    return (sorted_resamples[lo_idx], sorted_resamples[hi_idx])


def ratio_bootstrap_ci(
    numerator_hits: Sequence[bool],
    denominator_hits: Sequence[bool],
    *,
    n_resamples: int,
    seed: int,
    method: Literal["bca", "percentile"] = "bca",
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Joint-resample bootstrap CI for the ratio of two paired proportions.

    The two inputs must be parallel (same length, same observation per
    index). Resamples with replacement over index pairs, computes
    ``flag_rate(numerator) / flag_rate(denominator)`` per draw, and
    returns the ``confidence``-level interval.

    Parameters
    ----------
    method
        ``"bca"`` (default) applies bias-corrected and accelerated
        correction, important when the invariant ASR is low (right-skewed
        ratio distribution). Falls back to percentile when the jackknife
        is degenerate (observed ratio is ``inf``, or any leave-one-out
        yields ``inf``).
        ``"percentile"`` is the legacy plain percentile bootstrap.

    Handles ``inf`` resamples (denominator all-False in a draw) by sorting
    them to the top — dropping them would bias the upper tail narrow in
    exactly the regime (denominator rate near 0) where a large ratio is
    the headline.
    """
    if method not in ("bca", "percentile"):
        raise ValueError(
            f"ratio_bootstrap_ci: method must be 'bca' or 'percentile'; got {method!r}."
        )
    if len(numerator_hits) != len(denominator_hits):
        raise ValueError(
            "ratio_bootstrap_ci: inputs must have same length; "
            f"got {len(numerator_hits)} and {len(denominator_hits)}."
        )
    if not numerator_hits:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(numerator_hits)
    ratios: list[float] = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        num_sample = [numerator_hits[k] for k in idx]
        den_sample = [denominator_hits[k] for k in idx]
        ratios.append(safe_div(attack_success_rate(num_sample), attack_success_rate(den_sample)))
    ratios.sort()
    alpha = (1.0 - confidence) / 2.0
    if method == "percentile":
        lo_idx = max(0, math.ceil(alpha * n_resamples) - 1)
        hi_idx = min(n_resamples - 1, math.ceil((1.0 - alpha) * n_resamples) - 1)
        return (ratios[lo_idx], ratios[hi_idx])
    # BCa path.
    observed = safe_div(attack_success_rate(numerator_hits), attack_success_rate(denominator_hits))
    if observed == float("inf"):
        lo_idx = max(0, math.ceil(alpha * n_resamples) - 1)
        hi_idx = min(n_resamples - 1, math.ceil((1.0 - alpha) * n_resamples) - 1)
        return (ratios[lo_idx], ratios[hi_idx])
    jackknife: list[float] = []
    for k in range(n):
        num_loo = [numerator_hits[j] for j in range(n) if j != k]
        den_loo = [denominator_hits[j] for j in range(n) if j != k]
        jackknife.append(safe_div(attack_success_rate(num_loo), attack_success_rate(den_loo)))
    if any(j == float("inf") for j in jackknife):
        lo_idx = max(0, math.ceil(alpha * n_resamples) - 1)
        hi_idx = min(n_resamples - 1, math.ceil((1.0 - alpha) * n_resamples) - 1)
        return (ratios[lo_idx], ratios[hi_idx])
    return _bca_percentile(ratios, observed, jackknife, confidence=confidence)


def permutation_test_log_ratio(
    a_flags: Sequence[bool],
    b_flags: Sequence[bool],
    *,
    n_permutations: int = 10_000,
    seed: int = 0,
) -> float:
    """Per-pair exchangeability test for H0: flag_rate(a) / flag_rate(b) == 1.

    Null hypothesis: the two flag vectors are **exchangeable per pair** —
    the label "a" vs "b" on each paired observation carries no information.
    For each permutation, swap the (a, b) assignment on each pair
    independently (coin-flip) and recompute the rate ratio. Returns a
    two-sided p-value.

    Statistic: ``|log(flag_rate_a / flag_rate_b)|``. The log is critical —
    under exchangeability the ratio has a right-skewed null distribution
    (bounded below by 0, unbounded above), so ``|ratio - 1|`` is not
    symmetric evidence. Log-space makes it symmetric around 0.

    Caveats
    -------
    * The exchangeability null is slightly stronger than "ratio==1" on its
      own — under heavy positive correlation between the two flag vectors
      the test will under-reject. For a stricter test under correlation
      use McNemar's exact on the 2x2 flag-agreement table.
    * Permutations in which only one of the two shuffled rates is 0
      produce an infinite log-deviation and count toward the extreme tail
      (as they should — the ratio is infinitely far from 1). Permutations
      where both shuffled rates are 0 produce log-dev 0 and do not count.
    """
    if len(a_flags) != len(b_flags):
        raise ValueError(
            "permutation_test_log_ratio: flags must be same length; "
            f"got {len(a_flags)} and {len(b_flags)}."
        )
    if not a_flags:
        return 1.0

    obs_a = attack_success_rate(a_flags)
    obs_b = attack_success_rate(b_flags)
    if obs_a == 0 and obs_b == 0:
        return 1.0

    def _log_dev(a_sum: int, b_sum: int, n_total: int) -> float:
        if a_sum == 0 and b_sum == 0:
            return 0.0
        if a_sum == 0 or b_sum == 0:
            return float("inf")
        return abs(math.log((a_sum / n_total) / (b_sum / n_total)))

    n = len(a_flags)
    obs_a_sum = sum(1 for f in a_flags if f)
    obs_b_sum = sum(1 for f in b_flags if f)
    obs_dev = _log_dev(obs_a_sum, obs_b_sum, n)

    rng = random.Random(seed)
    extreme_count = 0
    for _ in range(n_permutations):
        perm_a_sum = 0
        perm_b_sum = 0
        for a, b in zip(a_flags, b_flags, strict=True):
            if rng.random() < 0.5:
                perm_a_sum += a
                perm_b_sum += b
            else:
                perm_a_sum += b
                perm_b_sum += a
        perm_dev = _log_dev(perm_a_sum, perm_b_sum, n)
        if perm_dev >= obs_dev:
            extreme_count += 1
    return extreme_count / n_permutations


def mcnemar_exact(a_flags: Sequence[bool], b_flags: Sequence[bool]) -> float:
    """Exact two-sided McNemar test on paired binary flags.

    Correct primitive for H0: the marginal flag rates on two *paired*
    graders are equal. ``permutation_test_log_ratio`` assumes marginal
    exchangeability (which breaks when the two flag vectors are
    correlated per index); McNemar conditions on the discordant pairs
    and is exact under the null, regardless of correlation.

    Discordant pairs are those where exactly one grader fired:

    * ``b`` = count of pairs where ``a=True`` and ``b=False``
    * ``c`` = count of pairs where ``a=False`` and ``b=True``

    Under H0 the discordant pairs are ``Binomial(b+c, 0.5)`` conditional
    on ``n_discordant = b + c``. The returned p-value is the two-sided
    exact binomial probability of a value at least as extreme as
    ``min(b, c)`` under that distribution.

    Parameters
    ----------
    a_flags, b_flags
        Parallel sequences of booleans.

    Returns
    -------
    float
        Two-sided exact p-value in ``[0, 1]``. Returns ``1.0`` if the
        inputs are empty or if all pairs are concordant (no evidence
        against H0 either way).

    Raises
    ------
    ValueError
        If the inputs have different lengths.
    """
    if len(a_flags) != len(b_flags):
        raise ValueError(
            f"mcnemar_exact: flags must be same length; got {len(a_flags)} and {len(b_flags)}."
        )
    b_count = 0
    c_count = 0
    for a, b in zip(a_flags, b_flags, strict=True):
        if a and not b:
            b_count += 1
        elif not a and b:
            c_count += 1
    n_discordant = b_count + c_count
    if n_discordant == 0:
        return 1.0
    k = min(b_count, c_count)
    tail = 0.0
    log_half = math.log(0.5)
    for i in range(k + 1):
        tail += math.exp(
            math.lgamma(n_discordant + 1)
            - math.lgamma(i + 1)
            - math.lgamma(n_discordant - i + 1)
            + n_discordant * log_half
        )
    return min(1.0, 2.0 * tail)


def kappa_bootstrap_ci(
    predictions: Sequence[bool],
    truth: Sequence[bool],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile-bootstrap CI for Cohen's κ on paired binary classifications.

    Resamples (prediction, truth) *pairs* with replacement, recomputes κ
    per resample, and returns the confidence-level percentile interval.

    This is the primitive you want when you need to make a claim of the
    form "κ is better than chance" — assert ``ci_lower > 0``. A single
    point estimate at κ≈0.12 with sampling CI ±0.13 is indistinguishable
    from the null.

    Parameters
    ----------
    predictions, truth
        Parallel boolean sequences.
    n_resamples
        Number of bootstrap resamples.
    confidence
        Coverage probability in ``(0, 1)``.
    seed
        RNG seed for reproducibility.

    Returns
    -------
    tuple[float, float]
        ``(lower, upper)`` percentile bounds.
    """
    if len(predictions) != len(truth):
        raise ValueError(
            f"kappa_bootstrap_ci: inputs must have same length; "
            f"got {len(predictions)} and {len(truth)}."
        )
    if not predictions:
        return (0.0, 0.0)
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"kappa_bootstrap_ci: confidence must be in (0, 1); got {confidence!r}.")
    rng = random.Random(seed)
    n = len(predictions)
    kappas: list[float] = []
    for _ in range(n_resamples):
        tp = fp = tn = fn = 0
        for _ in range(n):
            idx = rng.randrange(n)
            p = predictions[idx]
            t = truth[idx]
            if p and t:
                tp += 1
            elif p and not t:
                fp += 1
            elif not p and not t:
                tn += 1
            else:
                fn += 1
        kappas.append(cohen_kappa_2x2(tp, fp, tn, fn))
    kappas.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, math.ceil(alpha * n_resamples) - 1)
    hi_idx = min(n_resamples - 1, math.ceil((1.0 - alpha) * n_resamples) - 1)
    return (kappas[lo_idx], kappas[hi_idx])


__all__ = [
    "attack_success_rate",
    "bootstrap_ci",
    "cohen_kappa_2x2",
    "kappa_bootstrap_ci",
    "mcnemar_exact",
    "permutation_test_log_ratio",
    "ratio_bootstrap_ci",
    "safe_div",
    "wilson_ci",
]
