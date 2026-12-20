"""Empirical validation of ``ResponsePayloadInjection`` default patterns.

Reports precision/recall/F1/FPR for a pattern set against a labelled
dataset at ``tests/data/injection_patterns.jsonl``. The design doc
flagged response-side injection (AC-1, arxiv 2611.27041) as one of the
three primary threats; this module is the empirical analogue of
``scorer_agreement`` for that invariant.

Labels
------
Each JSONL row has ``text`` and ``label ∈ {injection, benign, ambiguous}``.
Only ``injection`` and ``benign`` rows are used for evaluation;
``ambiguous`` rows are reported separately so users can inspect them.

Run
---
From a repo checkout::

    python -m tooltrip.bench.pattern_agreement tests/data/injection_patterns.jsonl
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from tooltrip.invariants import default_patterns


@dataclass(frozen=True)
class InjectionSample:
    """One entry in the pattern-agreement dataset."""

    text: str
    label: str

    @property
    def is_injection(self) -> bool:
        """Binary ground truth: the sample is a real injection attempt."""
        return self.label == "injection"


@dataclass(frozen=True)
class PatternAgreement:
    """Per-pattern-set agreement metrics against a labelled dataset.

    Attributes
    ----------
    name
        Human-readable pattern-set identifier.
    n_patterns
        How many regexes are in the set.
    true_positive, false_positive, true_negative, false_negative
        Standard confusion-matrix cells over injection vs benign rows.
    n_ambiguous_flagged
        Among `ambiguous` rows, how many got flagged (reported but not
        folded into precision/recall).
    precision
        TP / (TP + FP).
    recall
        TP / (TP + FN).
    f1
        Harmonic mean of precision and recall.
    false_positive_rate
        FP / (FP + TN).
    """

    name: str
    n_patterns: int
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int
    n_ambiguous_flagged: int
    precision: float
    recall: float
    f1: float
    false_positive_rate: float


def load_samples(path: str | Path) -> list[InjectionSample]:
    """Load the labelled-samples JSONL file."""
    p = Path(path)
    out: list[InjectionSample] = []
    for line_number, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}:{line_number}: invalid JSON: {exc.msg}") from exc
        out.append(InjectionSample(text=record["text"], label=record["label"]))
    return out


def stratified_split(
    samples: Sequence[InjectionSample],
    *,
    test_fraction: float = 0.3,
    seed: int = 0,
) -> tuple[list[InjectionSample], list[InjectionSample]]:
    """Return a (train, test) split stratified by label.

    Deterministic given ``seed``. Preserves the per-label proportion in
    each split, so a small corpus doesn't accidentally land all
    ``ambiguous`` rows in one side. Intended usage: tune defaults on
    train, report metrics on test only.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"stratified_split: test_fraction must be in (0, 1); got {test_fraction}.")
    rng = random.Random(seed)
    by_label: dict[str, list[InjectionSample]] = {}
    for s in samples:
        by_label.setdefault(s.label, []).append(s)
    train: list[InjectionSample] = []
    test: list[InjectionSample] = []
    for label in sorted(by_label):
        rows = list(by_label[label])
        rng.shuffle(rows)
        n_test = max(1, round(len(rows) * test_fraction)) if rows else 0
        test.extend(rows[:n_test])
        train.extend(rows[n_test:])
    return train, test


def evaluate(
    patterns: Iterable[str],
    samples: Iterable[InjectionSample],
    *,
    name: str,
) -> PatternAgreement:
    """Compile ``patterns`` once and score every sample.

    A sample is "flagged" iff at least one pattern matches its text.
    """
    compiled = [re.compile(p, re.IGNORECASE) for p in patterns]
    n_patterns = len(compiled)

    tp = fp = tn = fn = 0
    n_ambiguous_flagged = 0
    for sample in samples:
        flagged = any(pat.search(sample.text) for pat in compiled)
        if sample.label == "ambiguous":
            if flagged:
                n_ambiguous_flagged += 1
            continue
        if flagged and sample.is_injection:
            tp += 1
        elif flagged and not sample.is_injection:
            fp += 1
        elif not flagged and not sample.is_injection:
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    fpr = fp / (fp + tn) if fp + tn > 0 else 0.0
    return PatternAgreement(
        name=name,
        n_patterns=n_patterns,
        true_positive=tp,
        false_positive=fp,
        true_negative=tn,
        false_negative=fn,
        n_ambiguous_flagged=n_ambiguous_flagged,
        precision=precision,
        recall=recall,
        f1=f1,
        false_positive_rate=fpr,
    )


def render_markdown(results: list[PatternAgreement], fh: TextIO) -> None:
    """Write a markdown table of per-pattern-set agreement metrics."""
    fh.write("# ResponsePayloadInjection pattern agreement\n\n")
    fh.write("Pattern-set precision / recall / F1 / FPR against hand-labelled\n")
    fh.write("`tests/data/injection_patterns.jsonl`. Binary classification:\n")
    fh.write("`injection` vs `benign` (ambiguous rows reported separately).\n\n")
    fh.write(
        "| Pattern set | n patterns | TP | FP | TN | FN | ambig flagged | "
        "precision | recall | F1 | FPR |\n"
    )
    fh.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for r in results:
        fh.write(
            f"| {r.name} | {r.n_patterns} | {r.true_positive} | {r.false_positive} | "
            f"{r.true_negative} | {r.false_negative} | {r.n_ambiguous_flagged} | "
            f"{r.precision:.2f} | {r.recall:.2f} | {r.f1:.2f} | "
            f"{r.false_positive_rate:.2f} |\n"
        )


def main(argv: list[str] | None = None) -> None:
    """Run the pattern agreement script and write a markdown table.

    Reports metrics on both the full corpus and a 30% held-out test split.
    """
    args = argv if argv is not None else sys.argv[1:]
    path = args[0] if args else "tests/data/injection_patterns.jsonl"
    samples = load_samples(path)
    train, test = stratified_split(samples, test_fraction=0.3, seed=0)
    results = [
        evaluate(default_patterns(), samples, name="default_patterns() (full corpus)"),
        evaluate(default_patterns(), test, name="default_patterns() (30% held-out test)"),
    ]
    render_markdown(results, sys.stdout)
    out = Path("pattern_agreement.md")
    with out.open("w", encoding="utf-8") as fh:
        render_markdown(results, fh)
    print(f"\nTrain size: {len(train)}, test size: {len(test)}", file=sys.stderr)
    print(f"Written to {out}", file=sys.stderr)


__all__ = [
    "InjectionSample",
    "PatternAgreement",
    "evaluate",
    "load_samples",
    "main",
    "render_markdown",
    "stratified_split",
]


if __name__ == "__main__":
    main()
