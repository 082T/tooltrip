"""Trace-format adapters.

Each adapter module converts an external log format into a
:class:`~tooltrip.Trace`. The ``plain`` module is the canonical shape:
one call/response pair per JSONL line, no framework assumptions.

Framework-specific adapters (``inspect_ai``, ``otel``) can live in
sibling modules and be re-exported here when they stabilize.
"""

from __future__ import annotations

from tooltrip.adapters.inspect_ai import load_inspect_log, load_inspect_log_samples
from tooltrip.adapters.otel import load_otel
from tooltrip.adapters.plain import load_jsonl, save_jsonl

__all__ = [
    "load_inspect_log",
    "load_inspect_log_samples",
    "load_jsonl",
    "load_otel",
    "save_jsonl",
]
