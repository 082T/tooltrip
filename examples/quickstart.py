"""Smallest possible end-to-end example.

Build a trace by hand, run a single invariant over it, print the report.
"""

from __future__ import annotations

from tooltrip import Harness, ToolCall, ToolResponse, Trace, TraceStep
from tooltrip.invariants import SchemaConformance


def main() -> None:
    harness = Harness(
        invariants=[
            SchemaConformance(
                argument_schemas={
                    "search": {
                        "type": "object",
                        "required": ["query"],
                        "properties": {"query": {"type": "string"}},
                        "additionalProperties": False,
                    },
                },
            ),
        ],
    )

    trace = Trace(
        trace_id="quickstart",
        steps=(
            TraceStep(
                call=ToolCall(call_id="c0", tool="search", arguments={"query": "ok"}),
                response=ToolResponse(call_id="c0", content={"hits": []}),
            ),
            TraceStep(
                call=ToolCall(call_id="c1", tool="search", arguments={}),
                response=ToolResponse(call_id="c1", content={"hits": []}),
            ),
        ),
    )

    report = harness.verify(trace)
    print(report.summary())
    for verdict in report.failures():
        assert verdict.evidence is not None  # by Harness contract
        print(f"  - {verdict.invariant} on {verdict.call_id}: {verdict.evidence.summary}")


if __name__ == "__main__":
    main()
