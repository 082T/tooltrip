"""Exception hierarchy for tooltrip.

All exceptions raised from tooltrip code inherit from :class:`ToolTripError`,
so downstream users can catch a single base class to isolate failures
originating in this library.
"""

from __future__ import annotations


class ToolTripError(Exception):
    """Base class for all tooltrip errors."""


class ConfigError(ToolTripError):
    """Invalid or missing configuration on an invariant, harness, or adapter."""


class TraceParseError(ToolTripError):
    """A trace could not be parsed from its source format."""


class InvariantError(ToolTripError):
    """An invariant failed to execute (distinct from an invariant returning fail).

    Raised when :meth:`Invariant.check` itself cannot run — e.g. a required
    scorer backend is missing or an evidence payload cannot be serialized.
    A plain fail verdict is *not* an error and should not raise.
    """


class MissingDependencyError(ToolTripError):
    """An optional dependency required for a feature is not installed."""

    def __init__(self, package: str, extra: str, feature: str) -> None:
        super().__init__(
            f"tooltrip's {feature} requires the `{package}` package. "
            f"Install it with: pip install 'tooltrip[{extra}]'"
        )
        self.package = package
        self.extra = extra
        self.feature = feature
