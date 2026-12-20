from __future__ import annotations

from tooltrip.exceptions import (
    ConfigError,
    InvariantError,
    MissingDependencyError,
    ToolTripError,
    TraceParseError,
)


def test_single_root() -> None:
    for exc_cls in (ConfigError, TraceParseError, InvariantError, MissingDependencyError):
        assert issubclass(exc_cls, ToolTripError)


def test_missing_dependency_message() -> None:
    err = MissingDependencyError(
        package="transformers",
        extra="nli",
        feature="FabricationDivergence",
    )
    assert err.package == "transformers"
    assert err.extra == "nli"
    assert "tooltrip[nli]" in str(err)
    assert "FabricationDivergence" in str(err)
