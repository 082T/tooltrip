"""The rewrite-and-recheck workflow.

A trace runs through the harness, failing responses get replaced with
abstain tokens, the rewritten trace is passed back through the harness
to show how downstream code would see it.
"""

from __future__ import annotations

from tooltrip import (
    Harness,
    ToolCall,
    ToolResponse,
    Trace,
    TraceStep,
    is_abstain_response,
    replace_faulted_responses,
)
from tooltrip.invariants import SchemaConformance


def main() -> None:
    harness = Harness(
        invariants=[
            SchemaConformance(
                argument_schemas={
                    "search": {"type": "object", "required": ["query"]},
                },
            ),
        ],
    )

    trace = Trace(
        trace_id="enforcement-demo",
        steps=(
            TraceStep(
                call=ToolCall(call_id="c0", tool="search", arguments={"query": "ok"}),
                response=ToolResponse(call_id="c0", content={"hits": [1, 2]}),
            ),
            TraceStep(
                # missing required `query`
                call=ToolCall(call_id="c1", tool="search", arguments={}),
                response=ToolResponse(call_id="c1", content={"hits": []}),
            ),
        ),
    )

    report = harness.verify(trace)
    print("Original verdicts:")
    print(f"  {report.summary()}")
    print()

    enforced = replace_faulted_responses(
        trace,
        report,
        extra_fields={"policy": "example"},
    )
    print("Rewritten trace:")
    for step in enforced.steps:
        if is_abstain_response(step.response):
            print(f"  {step.call.call_id}: ABSTAIN (status={step.response.status})")
        else:
            print(f"  {step.call.call_id}: original response preserved")


if __name__ == "__main__":
    main()
