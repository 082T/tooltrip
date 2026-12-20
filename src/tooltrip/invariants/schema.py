"""SchemaConformance invariant.

Validates tool-call arguments and tool-response content against
user-registered JSON Schemas (Draft 2020-12). Catches malformed arguments
that reach a tool and silently-wrong response payloads that the agent would
otherwise have to reason around.

The invariant separates argument and response schemas so one can be enforced
without the other — a common case is validating what the agent sends
(argument-level attack surface) without constraining what comes back
(opaque third-party APIs).
"""

from __future__ import annotations

from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from tooltrip.exceptions import ConfigError
from tooltrip.invariants.base import Invariant
from tooltrip.types import CheckContext, JsonValue, ToolCall, ToolResponse, Verdict


class SchemaConformance(Invariant):
    """Validate call arguments and/or response content against JSON Schemas.

    Parameters
    ----------
    argument_schemas
        Map from tool name to a Draft 2020-12 JSON Schema that
        ``call.arguments`` must satisfy for that tool.
    response_schemas
        Map from tool name to a Draft 2020-12 JSON Schema that
        ``response.content`` must satisfy for that tool.
    strict
        When ``True``, a tool observed in the trace that has no schema
        registered (in *either* map) produces FAIL. When ``False`` (the
        default), such a tool produces ABSTAIN. Use ``strict=True`` when
        your threat model is "every tool must have a declared contract."

    Raises
    ------
    ConfigError
        If neither map has entries, or if a registered schema does not
        itself validate as a Draft 2020-12 schema.

    Notes
    -----
    Schemas are compiled at construction time so a malformed schema fails
    fast with :class:`~tooltrip.exceptions.ConfigError` rather than raising
    mid-trace.

    When a schema is registered for a tool, all :meth:`iter_errors` matches
    are collected into the FAIL verdict's evidence under
    ``fields["violations"]``. Each entry has ``where`` (``"arguments"`` or
    ``"response"``), ``path`` (absolute JSON Pointer-like segment list),
    ``message``, and ``validator`` (the JSON Schema keyword that failed).

    Examples
    --------
    >>> inv = SchemaConformance(
    ...     argument_schemas={
    ...         "search": {"type": "object", "required": ["query"]},
    ...     },
    ... )
    >>> inv.name
    'SchemaConformance'
    """

    def __init__(
        self,
        *,
        argument_schemas: dict[str, dict[str, Any]] | None = None,
        response_schemas: dict[str, dict[str, Any]] | None = None,
        strict: bool = False,
    ) -> None:
        self._arg_validators = _compile_schemas(argument_schemas, kind="argument")
        self._resp_validators = _compile_schemas(response_schemas, kind="response")
        if not self._arg_validators and not self._resp_validators:
            raise ConfigError(
                "SchemaConformance requires at least one of `argument_schemas` "
                "or `response_schemas` to be non-empty."
            )
        self._strict = strict

    def check(
        self,
        call: ToolCall,
        response: ToolResponse,
        ctx: CheckContext,
    ) -> Verdict:
        """Validate the call/response pair against registered schemas."""
        arg_validator = self._arg_validators.get(call.tool)
        resp_validator = self._resp_validators.get(call.tool)

        if arg_validator is None and resp_validator is None:
            msg = f"no schema registered for tool {call.tool!r}"
            if self._strict:
                return self._fail(call, summary=msg, fields={"tool": call.tool})
            return self._abstain(call, summary=msg)

        violations: list[JsonValue] = []
        if arg_validator is not None:
            violations.extend(_collect_violations(arg_validator, call.arguments, where="arguments"))
        if resp_validator is not None:
            violations.extend(
                _collect_violations(resp_validator, response.content, where="response")
            )

        if not violations:
            return self._pass(call)
        return self._fail(
            call,
            summary=f"{len(violations)} schema violation(s) for tool {call.tool!r}",
            fields={"tool": call.tool, "violations": violations},
        )


def _compile_schemas(
    schemas: dict[str, dict[str, Any]] | None,
    *,
    kind: str,
) -> dict[str, Draft202012Validator]:
    """Validate + compile a tool→schema map.

    The ``kind`` label (``"argument"`` / ``"response"``) is only used in
    error messages so the user knows which map carried the bad schema.
    """
    if not schemas:
        return {}
    compiled: dict[str, Draft202012Validator] = {}
    for tool, schema in schemas.items():
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            raise ConfigError(
                f"SchemaConformance: {kind} schema for tool {tool!r} is not a "
                f"valid Draft 2020-12 schema: {exc.message}"
            ) from exc
        compiled[tool] = Draft202012Validator(schema)
    return compiled


def _collect_violations(
    validator: Draft202012Validator,
    instance: JsonValue,
    *,
    where: str,
) -> list[JsonValue]:
    """Convert jsonschema ValidationError objects to JSON-shaped dicts."""
    out: list[JsonValue] = []
    for err in validator.iter_errors(instance):
        out.append(
            {
                "where": where,
                "path": [_path_segment(p) for p in err.absolute_path],
                "message": err.message,
                "validator": str(err.validator),
            }
        )
    return out


def _path_segment(seg: object) -> JsonValue:
    """Normalize a jsonschema path segment to a JSON-safe type.

    ``absolute_path`` entries are int (list index) or str (object key); both
    are JsonValue-compatible already. This helper is defensive against
    future jsonschema versions widening the type.
    """
    if isinstance(seg, (int, str)):
        return seg
    return str(seg)


__all__ = ["SchemaConformance"]
