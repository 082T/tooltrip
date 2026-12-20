"""Synthetic environments with injectable fault modes.

Each stub exposes a small, deterministic tool surface so researchers can
build traces with known-bad behaviors for invariant evaluation and
benchmark replication. Stubs are pure Python with no external deps.

Every stub implements a :class:`StubEnv` protocol::

    env = StubRestAPI(fault_mode="silent_filter", seed=0)
    for call in script:
        response = env.respond(call)

Stubs do not run agents or produce agent text — they produce responses
to :class:`~tooltrip.ToolCall` instances. Pair them with a scripted or
live agent to build full traces.
"""

from __future__ import annotations

from tooltrip.envs.base import StubEnv
from tooltrip.envs.rest import StubRestAPI
from tooltrip.envs.shell import StubShell
from tooltrip.envs.vector import StubVectorStore

__all__ = ["StubEnv", "StubRestAPI", "StubShell", "StubVectorStore"]
