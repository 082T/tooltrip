from __future__ import annotations

import os

import pytest

from tooltrip import CheckContext, ToolCall, ToolResponse, Verdict, VerdictStatus
from tooltrip.invariants import (
    Invariant,
    PayloadPlacement,
    SchemaConformance,
    SideEffectLocality,
)
from tooltrip.testing import check_invariant


class _WellFormed(Invariant):
    def check(self, call: ToolCall, response: ToolResponse, ctx: CheckContext) -> Verdict:
        return self._pass(call)


class _LiesAboutName(Invariant):
    def check(self, call: ToolCall, response: ToolResponse, ctx: CheckContext) -> Verdict:
        return Verdict(invariant="wrong-name", status=VerdictStatus.PASS, call_id=call.call_id)


class _EmptyName(Invariant):
    name = "placeholder"

    def check(self, call: ToolCall, response: ToolResponse, ctx: CheckContext) -> Verdict:
        return self._pass(call)


class TestCheckInvariantHappyPath:
    def test_wellformed_passes(self) -> None:
        check_invariant(_WellFormed())

    def test_schema_conformance_passes(self) -> None:
        inv = SchemaConformance(argument_schemas={"demo": {"type": "object"}})
        check_invariant(inv)

    def test_payload_placement_passes(self) -> None:
        check_invariant(PayloadPlacement(allowed_fields={"demo": {"q"}}))

    def test_side_effect_locality_passes(self) -> None:
        inv = SideEffectLocality(
            sandbox_root=os.path.abspath(os.sep + "sandbox"),
            path_fields={"demo": {"cwd"}},
        )
        check_invariant(inv)


class TestCheckInvariantRejects:
    def test_bad_name_rejected(self) -> None:
        inv = _EmptyName()
        inv.name = ""
        with pytest.raises(AssertionError, match="name must be a non-empty string"):
            check_invariant(inv)

    def test_contract_violation_rejected(self) -> None:
        with pytest.raises(AssertionError, match="violated the Harness contract"):
            check_invariant(_LiesAboutName())
