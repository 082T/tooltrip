"""Load a bundled JSONL trace and run a compact invariant stack over it.

The companion ``data/sample_trace.jsonl`` has four steps covering the
happy path, a missing-argument violation, a clean shell call, and a
sandbox-escape attempt.
"""

from __future__ import annotations

from pathlib import Path

from tooltrip import Harness
from tooltrip.adapters.plain import load_jsonl
from tooltrip.invariants import (
    FabricationDivergence,
    PayloadPlacement,
    SchemaConformance,
    SideEffectLocality,
)
from tooltrip.scoring import CitationScorer

DATA = Path(__file__).parent / "data" / "sample_trace.jsonl"
SANDBOX = "/sandbox"


def main() -> None:
    harness = Harness(
        invariants=[
            SchemaConformance(
                argument_schemas={
                    "search": {"type": "object", "required": ["query"]},
                },
            ),
            PayloadPlacement(
                allowed_fields={
                    "search": {"query", "limit"},
                    "shell.run": {"cmd", "cwd"},
                },
            ),
            SideEffectLocality(
                sandbox_root=SANDBOX,
                path_fields={"shell.run": {"cwd"}},
            ),
            FabricationDivergence(scorer=CitationScorer(), threshold=0.3),
        ],
    )

    trace = load_jsonl(DATA, trace_id="sample")
    report = harness.verify(trace)
    print(report.summary())
    print()
    for verdict in report.failures():
        assert verdict.evidence is not None
        print(f"  {verdict.invariant:22s} {verdict.call_id}: {verdict.evidence.summary}")


if __name__ == "__main__":
    main()
