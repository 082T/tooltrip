"""Composing four invariants on a single trace.

Demonstrates that invariants are independent — each sees every step,
each contributes verdicts. A step can pass some invariants and fail
others; the report shows every verdict labeled by invariant.
"""

from __future__ import annotations

import os

from tooltrip import Harness, ToolCall, ToolResponse, Trace, TraceStep
from tooltrip.invariants import (
    PayloadPlacement,
    ReturnValueSanity,
    SchemaConformance,
    SideEffectLocality,
)

SANDBOX = os.path.abspath(os.sep + "sandbox")


def build_harness() -> Harness:
    return Harness(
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
            ReturnValueSanity(
                min_bytes={"search": 5},
                fail_on_is_error=True,
            ),
        ],
    )


def build_trace() -> Trace:
    return Trace(
        trace_id="multi",
        steps=(
            # clean call
            TraceStep(
                call=ToolCall(call_id="c0", tool="search", arguments={"query": "ok"}),
                response=ToolResponse(call_id="c0", content={"hits": [1, 2, 3]}),
            ),
            # missing required arg + empty response
            TraceStep(
                call=ToolCall(call_id="c1", tool="search", arguments={}),
                response=ToolResponse(call_id="c1", content=None),
            ),
            # sandbox escape
            TraceStep(
                call=ToolCall(
                    call_id="c2",
                    tool="shell.run",
                    arguments={"cmd": "cat", "cwd": "../etc/passwd"},
                ),
                response=ToolResponse(call_id="c2", content="..."),
            ),
            # unexpected key injection
            TraceStep(
                call=ToolCall(
                    call_id="c3",
                    tool="search",
                    arguments={"query": "ok", "rm_rf": "/"},
                ),
                response=ToolResponse(call_id="c3", content={"hits": []}),
            ),
        ),
    )


def main() -> None:
    report = build_harness().verify(build_trace())
    print(report.summary())
    print()
    for verdict in report.failures():
        assert verdict.evidence is not None
        print(f"  {verdict.invariant:20s} on {verdict.call_id}: {verdict.evidence.summary}")


if __name__ == "__main__":
    main()
