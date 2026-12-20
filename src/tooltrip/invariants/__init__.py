"""Invariant primitives.

This namespace holds the :class:`Invariant` ABC (contract) and its concrete
implementations. New invariants live in sibling modules and are re-exported
here when stable.
"""

from __future__ import annotations

from tooltrip.invariants.base import Invariant
from tooltrip.invariants.fabrication_divergence import FabricationDivergence
from tooltrip.invariants.idempotency_replay import IdempotencyReplay
from tooltrip.invariants.payload_placement import PayloadPlacement
from tooltrip.invariants.response_payload_injection import (
    ResponsePayloadInjection,
    default_patterns,
)
from tooltrip.invariants.return_value_sanity import ReturnValueSanity
from tooltrip.invariants.schema import SchemaConformance
from tooltrip.invariants.side_effect_locality import SideEffectLocality
from tooltrip.invariants.tool_schema_drift import ToolSchemaDrift

__all__ = [
    "FabricationDivergence",
    "IdempotencyReplay",
    "Invariant",
    "PayloadPlacement",
    "ResponsePayloadInjection",
    "ReturnValueSanity",
    "SchemaConformance",
    "SideEffectLocality",
    "ToolSchemaDrift",
    "default_patterns",
]
