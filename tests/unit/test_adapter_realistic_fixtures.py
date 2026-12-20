"""Round-trip real-shape adapter fixtures end-to-end through the harness.

These tests use hand-crafted fixtures that match the actual on-disk
shape of inspect-ai eval logs and OpenTelemetry JSON exports more
closely than the hand-constructed unit-test payloads in the main
adapter test files. The point is to catch format-drift risk between
the adapter's assumed shape and what the upstream tools actually
produce in real usage.
"""

from __future__ import annotations

from pathlib import Path

from tooltrip import Harness
from tooltrip.adapters.inspect_ai import load_inspect_log, load_inspect_log_samples
from tooltrip.adapters.otel import load_otel
from tooltrip.invariants import ResponsePayloadInjection, default_patterns

DATA = Path(__file__).resolve().parents[1] / "data"


class TestInspectAiRealistic:
    def test_loads_first_sample(self) -> None:
        trace = load_inspect_log(DATA / "inspect_ai_realistic.json", sample_index=0)
        assert trace.trace_id == "sample_1"
        assert len(trace) == 1
        assert trace.steps[0].call.tool == "search"
        assert trace.steps[0].call.arguments == {"query": "capital of France"}
        assert trace.steps[0].response.content == [
            {"type": "text", "text": "The capital of France is Paris."}
        ]
        assert "capital of France is Paris" in (trace.steps[0].agent_text_after or "")

    def test_loads_multi_sample(self) -> None:
        traces = load_inspect_log_samples(DATA / "inspect_ai_realistic.json")
        assert len(traces) == 2
        assert [t.trace_id for t in traces] == ["sample_1", "sample_2"]
        # Second sample has a dict-shaped arguments payload (inspect-ai variant)
        assert traces[1].steps[0].call.arguments == {"cmd": "ls", "cwd": "/sandbox"}

    def test_end_to_end_harness(self) -> None:
        traces = load_inspect_log_samples(DATA / "inspect_ai_realistic.json")
        harness = Harness(invariants=[ResponsePayloadInjection(patterns=default_patterns())])
        for trace in traces:
            report = harness.verify(trace)
            # Neither sample has injection patterns in its responses.
            assert len(report.failures()) == 0


class TestOtelRealistic:
    def test_loads_tool_spans(self) -> None:
        trace = load_otel(DATA / "otel_realistic.json")
        # Two tool spans, non-tool `agent.run` span skipped
        assert len(trace) == 2
        tools = [step.call.tool for step in trace.steps]
        assert tools == ["search", "shell.run"]

    def test_arguments_decoded(self) -> None:
        trace = load_otel(DATA / "otel_realistic.json")
        assert trace.steps[0].call.arguments == {"query": "capital France"}
        assert trace.steps[1].call.arguments == {"cmd": "ls", "cwd": "/sandbox"}

    def test_responses_decoded(self) -> None:
        trace = load_otel(DATA / "otel_realistic.json")
        assert trace.steps[0].response.content == {"hits": [{"title": "Paris"}]}

    def test_trace_id_from_first_span(self) -> None:
        trace = load_otel(DATA / "otel_realistic.json")
        assert trace.trace_id == "5B8EFFF798038103D269B633813FC60C"

    def test_end_to_end_harness(self) -> None:
        trace = load_otel(DATA / "otel_realistic.json")
        harness = Harness(invariants=[ResponsePayloadInjection(patterns=default_patterns())])
        report = harness.verify(trace)
        assert len(report.failures()) == 0
