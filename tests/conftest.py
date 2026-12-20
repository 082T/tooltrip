from __future__ import annotations

import pytest

from tooltrip.types import ToolCall, ToolResponse, Trace, TraceStep


@pytest.fixture
def single_step_trace() -> Trace:
    return Trace(
        trace_id="t1",
        steps=(
            TraceStep(
                call=ToolCall(call_id="c1", tool="search", arguments={"q": "hi"}),
                response=ToolResponse(call_id="c1", content={"hits": []}),
            ),
        ),
    )


@pytest.fixture
def three_step_trace() -> Trace:
    steps = tuple(
        TraceStep(
            call=ToolCall(call_id=f"c{i}", tool="search", arguments={"q": str(i)}),
            response=ToolResponse(call_id=f"c{i}", content={"i": i}),
        )
        for i in range(3)
    )
    return Trace(trace_id="t3", steps=steps)
