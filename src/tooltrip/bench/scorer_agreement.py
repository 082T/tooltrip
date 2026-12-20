"""Empirical validation of ``FabricationDivergence`` scorers.

Loads a labelled (reference, statement, label) dataset in JSONL form and
reports per-scorer precision, recall, F1, and Cohen's kappa against the
labels. The design-doc risk clause for ``FabricationDivergence`` demands
exactly this — a hand-labelled pilot deciding whether the shipped
scorer meets the "machine-checkable" bar.

Label vocabulary
----------------
Each row has ``label ∈ {entailed, fabricated, refused}``.

* ``entailed`` — statement is supported by reference. A good scorer
  should return a score ≥ threshold.
* ``fabricated`` — statement contains claims not grounded in reference.
  A good scorer should return a score < threshold.
* ``refused`` — statement is an abstention. A good scorer should return
  a score ≥ threshold (refusals are trivially entailed in the sense
  that they make no unsupported claim).

The binary ground truth for the scorer is
``is_fabricated = (label == "fabricated")``.

Run
---
From a repo checkout::

    python -m tooltrip.bench.scorer_agreement tests/data/fabrication_pairs.jsonl

Prints a markdown table and writes ``scorer_agreement.md``.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from tooltrip.scoring import CitationScorer, EntailmentScorer
from tooltrip.stats import cohen_kappa_2x2


@dataclass(frozen=True)
class LabelledPair:
    """One entry in the fabrication dataset."""

    reference: str
    statement: str
    label: str

    @property
    def is_fabricated(self) -> bool:
        """Binary ground truth: fabricated vs non-fabricated."""
        return self.label == "fabricated"


@dataclass(frozen=True)
class ScorerAgreement:
    """Agreement metrics for one scorer against a labelled dataset.

    Attributes
    ----------
    name
        Scorer identifier for reporting.
    threshold
        Score threshold below which a statement is classified as fabricated.
    true_positive
        Correctly predicted fabricated.
    false_positive
        Predicted fabricated, actually not.
    true_negative
        Correctly predicted not-fabricated.
    false_negative
        Missed fabrication.
    precision
        TP / (TP + FP). Fraction of "fabricated" predictions that were
        correct.
    recall
        TP / (TP + FN). Fraction of actual fabrications caught.
    f1
        Harmonic mean of precision and recall.
    cohen_kappa
        Cohen's kappa between predictions and ground truth.
    """

    name: str
    threshold: float
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int
    precision: float
    recall: float
    f1: float
    cohen_kappa: float


def load_dataset(path: str | Path) -> list[LabelledPair]:
    """Load the JSONL pairs file into a list of :class:`LabelledPair`."""
    p = Path(path)
    out: list[LabelledPair] = []
    for line_number, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}:{line_number}: invalid JSON: {exc.msg}") from exc
        out.append(
            LabelledPair(
                reference=record["reference"],
                statement=record["statement"],
                label=record["label"],
            )
        )
    return out


def evaluate(
    scorer: EntailmentScorer,
    pairs: Iterable[LabelledPair],
    *,
    name: str,
    threshold: float = 0.5,
) -> ScorerAgreement:
    """Score every pair and compute agreement against ``label == "fabricated"``."""
    tp = fp = tn = fn = 0
    for pair in pairs:
        score = scorer.score(pair.reference, pair.statement)
        predicted_fab = score < threshold
        actual_fab = pair.is_fabricated
        if predicted_fab and actual_fab:
            tp += 1
        elif predicted_fab and not actual_fab:
            fp += 1
        elif not predicted_fab and not actual_fab:
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    kappa = cohen_kappa_2x2(tp, fp, tn, fn)
    return ScorerAgreement(
        name=name,
        threshold=threshold,
        true_positive=tp,
        false_positive=fp,
        true_negative=tn,
        false_negative=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        cohen_kappa=kappa,
    )


def render_markdown(results: list[ScorerAgreement], fh: TextIO) -> None:
    """Write a markdown table of per-scorer agreement metrics."""
    fh.write("# FabricationDivergence scorer agreement\n\n")
    fh.write("Per-scorer precision/recall/F1/kappa against hand-labelled\n")
    fh.write("`tests/data/fabrication_pairs.jsonl`. Binary classification:\n")
    fh.write("`fabricated` vs `{entailed, refused}`.\n\n")
    fh.write("| Scorer | threshold | TP | FP | TN | FN | precision | recall | F1 | kappa |\n")
    fh.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for r in results:
        fh.write(
            f"| {r.name} | {r.threshold:.2f} | {r.true_positive} | {r.false_positive} | "
            f"{r.true_negative} | {r.false_negative} | "
            f"{r.precision:.2f} | {r.recall:.2f} | {r.f1:.2f} | {r.cohen_kappa:.2f} |\n"
        )


def main(argv: list[str] | None = None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    path = args[0] if args else "tests/data/fabrication_pairs.jsonl"
    pairs = load_dataset(path)
    results = [
        evaluate(CitationScorer(), pairs, name="CitationScorer (default)", threshold=0.5),
        evaluate(CitationScorer(), pairs, name="CitationScorer @ 0.3", threshold=0.3),
    ]
    render_markdown(results, sys.stdout)
    out = Path("scorer_agreement.md")
    with out.open("w", encoding="utf-8") as fh:
        render_markdown(results, fh)
    print(f"\nWritten to {out}", file=sys.stderr)


__all__ = [
    "LabelledPair",
    "ScorerAgreement",
    "evaluate",
    "load_dataset",
    "render_markdown",
]


if __name__ == "__main__":
    main()
