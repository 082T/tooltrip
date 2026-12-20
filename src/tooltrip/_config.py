"""Pydantic models for the ``tooltrip verify --config`` JSON schema.

A single validated entry point for building a :class:`~tooltrip.Harness`
from a user-supplied config dict. Validation errors are re-raised as
:class:`~tooltrip.exceptions.ConfigError` so the CLI's error-handling
contract stays uniform.

The :meth:`HarnessConfig.build` method is the canonical translator from
a validated config → :class:`Harness`; library consumers (not just the
CLI) can use it to spin up a stack from JSON without writing Python.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from tooltrip.exceptions import ConfigError

if TYPE_CHECKING:
    from tooltrip.core import Harness


class _Forbid(BaseModel):
    """Pydantic base with ``extra="forbid"`` — typos become errors."""

    model_config = ConfigDict(extra="forbid")


class SchemaConformanceConfig(_Forbid):
    argument_schemas: dict[str, dict[str, Any]] | None = None
    response_schemas: dict[str, dict[str, Any]] | None = None
    strict: bool = False


class PayloadPlacementConfig(_Forbid):
    allowed_fields: dict[str, list[str]]
    nested: bool = False
    strict: bool = False


class SideEffectLocalityConfig(_Forbid):
    sandbox_root: str | None = None
    path_fields: dict[str, list[str]] | None = None
    command_fields: dict[str, list[str]] | None = None
    strict: bool = False


class ReturnValueSanityConfig(_Forbid):
    min_bytes: dict[str, int] | None = None
    max_bytes: dict[str, int] | None = None
    fail_on_is_error: bool = False
    strict: bool = False


class IdempotencyReplayConfig(_Forbid):
    tools: list[str] | None = None
    ignore_response_keys: list[str] | None = None


class ToolSchemaDriftConfig(_Forbid):
    tools: list[str] | None = None
    anchor: Literal["first", "largest"] = "first"


class ResponsePayloadInjectionConfig(_Forbid):
    use_default_patterns: bool = True
    patterns: list[str] | None = None
    include_status: bool = False

    @model_validator(mode="after")
    def _at_least_one_pattern_source(self) -> ResponsePayloadInjectionConfig:
        if not self.use_default_patterns and not self.patterns:
            raise ValueError(
                "response_payload_injection: set `use_default_patterns: true` "
                "or provide a non-empty `patterns` list."
            )
        return self


class HarnessConfig(_Forbid):
    """Top-level verify-config schema.

    Every invariant section is optional; only the sections present are
    instantiated. ``sandbox_root`` at the top level is a convenience for
    :class:`SideEffectLocality`; it can also be set inside that section.
    """

    sandbox_root: str | None = None
    schema_conformance: SchemaConformanceConfig | None = None
    payload_placement: PayloadPlacementConfig | None = None
    side_effect_locality: SideEffectLocalityConfig | None = None
    return_value_sanity: ReturnValueSanityConfig | None = None
    idempotency_replay: IdempotencyReplayConfig | None = None
    tool_schema_drift: ToolSchemaDriftConfig | None = None
    response_payload_injection: ResponsePayloadInjectionConfig | None = None

    def build(self) -> Harness:
        """Instantiate a :class:`~tooltrip.Harness` from this validated config.

        Raises
        ------
        ConfigError
            If no invariant sections are configured, or if
            ``side_effect_locality`` is set without a sandbox root.
        """
        # Imported lazily to keep `_config` import-time cheap and to avoid a
        # cycle via `tooltrip.invariants → tooltrip.core`.
        from tooltrip.core import Harness
        from tooltrip.invariants import (
            IdempotencyReplay,
            Invariant,
            PayloadPlacement,
            ResponsePayloadInjection,
            ReturnValueSanity,
            SchemaConformance,
            SideEffectLocality,
            ToolSchemaDrift,
            default_patterns,
        )

        invariants: list[Invariant] = []

        if self.schema_conformance is not None:
            sc = self.schema_conformance
            invariants.append(
                SchemaConformance(
                    argument_schemas=sc.argument_schemas,
                    response_schemas=sc.response_schemas,
                    strict=sc.strict,
                )
            )
        if self.payload_placement is not None:
            pp = self.payload_placement
            invariants.append(
                PayloadPlacement(
                    allowed_fields={k: set(v) for k, v in pp.allowed_fields.items()},
                    nested=pp.nested,
                    strict=pp.strict,
                )
            )
        if self.side_effect_locality is not None:
            sel = self.side_effect_locality
            sandbox = self.sandbox_root or sel.sandbox_root
            if sandbox is None:
                raise ConfigError(
                    "side_effect_locality requires `sandbox_root` at top level "
                    "or in its own section."
                )
            invariants.append(
                SideEffectLocality(
                    sandbox_root=sandbox,
                    path_fields=(
                        {k: set(v) for k, v in sel.path_fields.items()}
                        if sel.path_fields is not None
                        else None
                    ),
                    command_fields=(
                        {k: set(v) for k, v in sel.command_fields.items()}
                        if sel.command_fields is not None
                        else None
                    ),
                    strict=sel.strict,
                )
            )
        if self.return_value_sanity is not None:
            rvs = self.return_value_sanity
            invariants.append(
                ReturnValueSanity(
                    min_bytes=rvs.min_bytes,
                    max_bytes=rvs.max_bytes,
                    fail_on_is_error=rvs.fail_on_is_error,
                    strict=rvs.strict,
                )
            )
        if self.idempotency_replay is not None:
            ir = self.idempotency_replay
            invariants.append(
                IdempotencyReplay(
                    tools=ir.tools,
                    ignore_response_keys=ir.ignore_response_keys,
                )
            )
        if self.tool_schema_drift is not None:
            tsd = self.tool_schema_drift
            invariants.append(ToolSchemaDrift(tools=tsd.tools, anchor=tsd.anchor))
        if self.response_payload_injection is not None:
            rpi = self.response_payload_injection
            # Validator guarantees exactly one of use_default_patterns or
            # a non-empty `patterns` is active.
            patterns = default_patterns() if rpi.use_default_patterns else rpi.patterns or []
            invariants.append(
                ResponsePayloadInjection(
                    patterns=patterns,
                    include_status=rpi.include_status,
                )
            )

        if not invariants:
            raise ConfigError(
                "No invariants configured. Add at least one section to the config JSON."
            )
        return Harness(invariants=invariants)


def parse_harness_config(raw: dict[str, Any]) -> HarnessConfig:
    """Validate a raw dict against :class:`HarnessConfig`.

    Raises
    ------
    ConfigError
        If the dict contains unknown keys, missing-required fields, or
        type mismatches. The underlying :class:`pydantic.ValidationError`
        is chained via ``__cause__``.
    """
    try:
        return HarnessConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid harness config: {_format_validation_error(exc)}") from exc


def _format_validation_error(exc: ValidationError) -> str:
    """Flatten pydantic's error list into a short string."""
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err["loc"])
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts) if parts else str(exc)


__all__ = [
    "HarnessConfig",
    "IdempotencyReplayConfig",
    "PayloadPlacementConfig",
    "ResponsePayloadInjectionConfig",
    "ReturnValueSanityConfig",
    "SchemaConformanceConfig",
    "SideEffectLocalityConfig",
    "ToolSchemaDriftConfig",
    "parse_harness_config",
]
