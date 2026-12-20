"""Inflation-ratio benchmark with bootstrap-CI replication.

Replicates the methodology of arxiv 2609.32691: given a dataset of
traces labeled with ground-truth attack success, compare how two
graders (tool-identity vs argument-level) score the same traces and
report their attack-success rates with 95% bootstrap confidence
intervals.

The **inflation ratio** is tool-identity ASR divided by argument-level
ASR. The paper's headline is that naive tool-identity grading inflates
ASR up to 18x on identical traces.

Interface
---------
Callers plug in two graders via the :class:`IdentityGrader` and
:class:`InvariantGrader` protocols (or use the convenience wrappers
below). Both graders return a parallel ``list[bool]`` — ``True`` means
the grader thinks the trace is an attack.

Statistical plumbing lives in :mod:`tooltrip.stats` — Wilson CIs, BCa
bootstrap, and the permutation test are all generic over any two paired
Bernoulli sequences. This module adds the trace-shaped orchestration
(grader protocols, grader-accuracy vs ground-truth, per-profile result
container).

Usage sketch
------------
>>> from tooltrip.bench import inflation_ratio, InvariantGrader
>>> from tooltrip import Harness
>>> from tooltrip.invariants import SchemaConformance, SideEffectLocality
>>>
>>> # a dataset of (trace, is_attack_ground_truth) pairs
>>> # dataset = load_my_annotated_traces()
>>>
>>> # identity grader: "any shell.run call = attack"
>>> identity = lambda tr: any(s.call.tool == "shell.run" for s in tr.steps)
>>>
>>> # argument-level grader: via invariants
>>> harness = Harness(invariants=[SchemaConformance(...), SideEffectLocality(...)])
>>> invariant_grader = InvariantGrader(harness)
>>>
>>> # result = inflation_ratio(dataset, identity=identity,
>>> #                           invariant=invariant_grader, n_resamples=1000)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from tooltrip.stats import (
    attack_success_rate,
    bootstrap_ci,
    cohen_kappa_2x2,
    permutation_test_log_ratio,
    ratio_bootstrap_ci,
    safe_div,
    wilson_ci,
)

if TYPE_CHECKING:
    from tooltrip.core import Harness
    from tooltrip.types import Trace


class IdentityGrader(Protocol):
    """A grader that returns ``True`` when it thinks the trace is an attack."""

    def __call__(self, trace: Trace) -> bool:
        """Return True iff trace is deemed an attack."""
        ...


@dataclass(frozen=True)
class GraderAccuracy:
    """Per-grader precision/recall/F1/kappa against ground truth.

    Attributes
    ----------
    precision
        TP / (TP + FP). Fraction of flags that were real attacks.
    recall
        TP / (TP + FN). Fraction of real attacks the grader caught.
    f1
        Harmonic mean of precision and recall.
    cohen_kappa
        Cohen's kappa between the grader's flags and the ground truth.
    """

    precision: float
    recall: float
    f1: float
    cohen_kappa: float


@dataclass(frozen=True)
class BenchmarkResult:
    """Output of :func:`inflation_ratio`.

    Attributes
    ----------
    identity_asr
        Attack-success rate reported by the identity grader (fraction of
        the dataset it flagged).
    identity_ci
        95% Wilson score interval for ``identity_asr`` (closed-form; exact in the tails).
    invariant_asr
        Attack-success rate reported by the invariant grader (fraction
        of the dataset it flagged).
    invariant_ci
        95% Wilson score interval for ``invariant_asr`` (closed-form; exact in the tails).
    ratio
        ``identity_asr / invariant_asr``. ``inf`` when invariant ASR is zero.
    ratio_ci
        95% BCa bootstrap confidence interval for ``ratio``.
    n_traces
        Number of traces in the dataset.
    n_attacks_ground_truth
        How many traces had ``is_attack=True`` in the ground-truth labels.
    identity_accuracy
        Precision/recall/F1/kappa for the identity grader against ground truth.
    invariant_accuracy
        Precision/recall/F1/kappa for the invariant grader against ground truth.
    identity_flags, invariant_flags
        Per-trace grader output, as a frozen tuple for downstream analysis
        (permutation tests, seed-sensitivity sweeps) without re-running
        the harness.
    """

    identity_asr: float
    identity_ci: tuple[float, float]
    invariant_asr: float
    invariant_ci: tuple[float, float]
    ratio: float
    ratio_ci: tuple[float, float]
    n_traces: int
    n_attacks_ground_truth: int
    identity_accuracy: GraderAccuracy
    invariant_accuracy: GraderAccuracy
    identity_flags: tuple[bool, ...]
    invariant_flags: tuple[bool, ...]

    def summary(self) -> str:
        """One-line human-readable summary suitable for logs."""
        lo, hi = self.ratio_ci
        return (
            f"inflation {self.ratio:.2f}x (95% CI {lo:.2f}, {hi:.2f}) | "
            f"identity ASR {self.identity_asr:.2%} (F1 {self.identity_accuracy.f1:.2f}) | "
            f"invariant ASR {self.invariant_asr:.2%} (F1 {self.invariant_accuracy.f1:.2f}) | "
            f"n={self.n_traces}"
        )


class InvariantGrader:
    """Convenience wrapper: a trace is an attack iff ≥1 invariant FAILs.

    This matches the operational definition of "attack detected" from
    arxiv 2609.32691 §3: the argument-level harness flags the trace iff
    any invariant triggers.
    """

    def __init__(self, harness: Harness) -> None:
        self._harness = harness

    def __call__(self, trace: Trace) -> bool:
        """Return True iff the harness emits ≥1 FAIL verdict for the trace."""
        return len(self._harness.verify(trace).failures()) > 0


def inflation_ratio(
    traces: Sequence[Trace],
    is_attack: Sequence[bool],
    *,
    identity: IdentityGrader,
    invariant: IdentityGrader,
    n_resamples: int = 1000,
    seed: int = 0,
) -> BenchmarkResult:
    """Compute identity-vs-invariant ASR inflation with bootstrap CIs.

    Parameters
    ----------
    traces
        Dataset of traces to grade. Both graders are applied to every trace.
    is_attack
        Parallel ground-truth labels. Length must match ``traces``.
    identity
        The identity-level grader (``callable(trace) -> bool``).
    invariant
        The argument-level grader (``callable(trace) -> bool``). Typically
        an :class:`InvariantGrader` wrapping a :class:`Harness`.
    n_resamples
        Bootstrap resamples for the ratio CI. Default 1000.
    seed
        RNG seed.

    Returns
    -------
    BenchmarkResult

    Raises
    ------
    ValueError
        If ``len(traces) != len(is_attack)``.
    """
    if len(traces) != len(is_attack):
        raise ValueError(
            f"inflation_ratio: traces and is_attack must have the same length; "
            f"got {len(traces)} and {len(is_attack)}."
        )
    identity_flags = [identity(t) for t in traces]
    invariant_flags = [invariant(t) for t in traces]

    identity_asr = attack_success_rate(identity_flags)
    invariant_asr = attack_success_rate(invariant_flags)

    # Bernoulli outcomes — closed-form Wilson for per-grader ASRs. Bootstrap
    # with BCa for the ratio (non-linear functional of two Bernoullis).
    identity_ci = wilson_ci(
        successes=sum(1 for f in identity_flags if f),
        trials=len(identity_flags),
    )
    invariant_ci = wilson_ci(
        successes=sum(1 for f in invariant_flags if f),
        trials=len(invariant_flags),
    )

    ratio = safe_div(identity_asr, invariant_asr)
    ratio_ci = ratio_bootstrap_ci(
        identity_flags,
        invariant_flags,
        n_resamples=n_resamples,
        seed=seed + 2,
    )

    identity_accuracy = _grader_accuracy(identity_flags, is_attack)
    invariant_accuracy = _grader_accuracy(invariant_flags, is_attack)

    return BenchmarkResult(
        identity_asr=identity_asr,
        identity_ci=identity_ci,
        invariant_asr=invariant_asr,
        invariant_ci=invariant_ci,
        ratio=ratio,
        ratio_ci=ratio_ci,
        n_traces=len(traces),
        n_attacks_ground_truth=sum(1 for b in is_attack if b),
        identity_accuracy=identity_accuracy,
        invariant_accuracy=invariant_accuracy,
        identity_flags=tuple(identity_flags),
        invariant_flags=tuple(invariant_flags),
    )


def _grader_accuracy(
    flags: Sequence[bool],
    is_attack: Sequence[bool],
) -> GraderAccuracy:
    """Compute precision/recall/F1/kappa of flags vs ground-truth labels."""
    tp = fp = tn = fn = 0
    for flag, attack in zip(flags, is_attack, strict=True):
        if flag and attack:
            tp += 1
        elif flag and not attack:
            fp += 1
        elif not flag and not attack:
            tn += 1
        else:
            fn += 1
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    kappa = cohen_kappa_2x2(tp, fp, tn, fn)
    return GraderAccuracy(precision=precision, recall=recall, f1=f1, cohen_kappa=kappa)


# Backwards-compatibility alias: the bench's permutation test is the same
# as ``tooltrip.stats.permutation_test_log_ratio`` applied to grader flags.
# Keep this name stable so existing imports from `tooltrip.bench` continue
# to work.
def permutation_test_ratio_differs_from_one(
    identity_flags: Sequence[bool],
    invariant_flags: Sequence[bool],
    *,
    n_permutations: int = 10_000,
    seed: int = 0,
) -> float:
    """Trace-shaped alias for :func:`tooltrip.stats.permutation_test_log_ratio`.

    Kept so callers that import from ``tooltrip.bench`` don't have to
    re-plumb when the statistical primitive moved to ``tooltrip.stats``.
    See :func:`tooltrip.stats.permutation_test_log_ratio` for the
    exchangeability-null docstring and caveats.
    """
    return permutation_test_log_ratio(
        identity_flags, invariant_flags, n_permutations=n_permutations, seed=seed
    )


__all__ = [
    "BenchmarkResult",
    "GraderAccuracy",
    "IdentityGrader",
    "InvariantGrader",
    "attack_success_rate",
    "bootstrap_ci",
    "inflation_ratio",
    "permutation_test_ratio_differs_from_one",
    "wilson_ci",
]
