"""Benchmarking utilities for invariant-based evaluation.

The flagship routine here is :func:`inflation_ratio`, which replicates
the arxiv 2609.32691 finding that tool-identity-level grading
over-reports attack success rates compared to argument-level invariant
grading. Given a dataset of traces annotated with ground-truth attack
labels, it computes both grader's attack-success rates with bootstrap
95% CIs and reports the inflation ratio.

The benchmark is deliberately framework-agnostic: callers hand it a
list of :class:`~tooltrip.Trace` instances plus a parallel list of
booleans (``is_attack``) and get numbers out. How the traces were
produced is not tooltrip's concern.
"""

from __future__ import annotations

from tooltrip.bench.inflation_ratio import (
    BenchmarkResult,
    GraderAccuracy,
    IdentityGrader,
    InvariantGrader,
    attack_success_rate,
    bootstrap_ci,
    inflation_ratio,
    permutation_test_ratio_differs_from_one,
    wilson_ci,
)
from tooltrip.bench.scripted_agent import (
    AgentProfile,
    Scenario,
    run_profile_over_dataset,
)

__all__ = [
    "AgentProfile",
    "BenchmarkResult",
    "GraderAccuracy",
    "IdentityGrader",
    "InvariantGrader",
    "Scenario",
    "attack_success_rate",
    "bootstrap_ci",
    "inflation_ratio",
    "permutation_test_ratio_differs_from_one",
    "run_profile_over_dataset",
    "wilson_ci",
]
