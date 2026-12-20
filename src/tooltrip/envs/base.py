"""StubEnv protocol.

Every synthetic environment in :mod:`tooltrip.envs` conforms to this
protocol so users can swap implementations and feed any script of
:class:`~tooltrip.ToolCall` instances through any env.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from tooltrip.types import ToolCall, ToolResponse


@runtime_checkable
class StubEnv(Protocol):
    """A deterministic, fault-injectable synthetic environment.

    Attributes
    ----------
    fault_mode
        Currently configured fault mode. ``"none"`` means the env is
        behaving correctly; any other value is specific to the
        implementing class.
    """

    fault_mode: str

    def respond(self, call: ToolCall) -> ToolResponse:
        """Return the stub's response to ``call``.

        Implementations must be deterministic: for a fixed ``fault_mode``
        and construction seed, ``respond`` on the same ``call`` must
        return the same ``ToolResponse`` across invocations.
        """
        ...

    @classmethod
    def available_faults(cls) -> list[str]:
        """Return the fault-mode strings this env supports."""
        ...


__all__ = ["StubEnv"]
