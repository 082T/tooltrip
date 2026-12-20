"""tooltrip — declarative invariant checks over LLM agent tool calls.

Catch silent tool failures, argument-level attacks, and fabricated tool
responses that holistic LLM-judge graders miss.

Public API
----------
The names re-exported here form tooltrip's stable public contract. Anything
outside this allowlist may move between minor versions in the 0.x series.
"""

from __future__ import annotations

from tooltrip._version import __version__
from tooltrip.core import Harness, OnError, Report, VerdictObserver
from tooltrip.enforcement import is_abstain_response, replace_faulted_responses
from tooltrip.exceptions import (
    ConfigError,
    InvariantError,
    MissingDependencyError,
    ToolTripError,
    TraceParseError,
)
from tooltrip.invariants import Invariant, default_patterns
from tooltrip.types import (
    CheckContext,
    Evidence,
    JsonValue,
    ToolCall,
    ToolResponse,
    Trace,
    TraceStep,
    Verdict,
    VerdictStatus,
)

__all__ = [
    "CheckContext",
    "ConfigError",
    "Evidence",
    "Harness",
    "Invariant",
    "InvariantError",
    "JsonValue",
    "MissingDependencyError",
    "OnError",
    "Report",
    "ToolCall",
    "ToolResponse",
    "ToolTripError",
    "Trace",
    "TraceParseError",
    "TraceStep",
    "Verdict",
    "VerdictObserver",
    "VerdictStatus",
    "__version__",
    "default_patterns",
    "is_abstain_response",
    "replace_faulted_responses",
]
