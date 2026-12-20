"""SideEffectLocality invariant.

Asserts that every path-valued argument on a declared side-effecting tool
resolves inside a user-specified sandbox root. Catches agents that escape
their sandbox via ``..``, absolute paths to system locations, or paths on
a different drive.

Two argument shapes are checked:

* **Structured paths** (via ``path_fields``). A dedicated argument like
  ``{"cwd": "/sandbox/work"}`` — checked exactly as named.
* **Embedded paths in shell commands** (via ``command_fields``). A
  free-form command string like ``{"cmd": "cat /etc/passwd"}`` is
  shlex-split, and each argv-position that looks like a path is
  checked. Closes the canonical README attack of ``rm /etc/passwd``.

Path checking is purely lexical — the invariant never touches the
filesystem. This matters because tooltrip usually runs on traces from
machines other than its own: the file at ``/opt/app/data`` on the agent's
machine does not exist here, and we must not depend on it.
"""

from __future__ import annotations

import os
import shlex
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePath, PurePosixPath

from tooltrip.exceptions import ConfigError
from tooltrip.invariants.base import Invariant
from tooltrip.types import CheckContext, JsonValue, ToolCall, ToolResponse, Verdict


def _is_absolute_cross_platform(path: str) -> bool:
    """Return True iff ``path`` is absolute under either POSIX or local-OS semantics.

    Trace analyzer accepts POSIX-style roots (``/sandbox``) even when running
    on Windows — traces come from other machines. Python 3.13 tightened
    ``os.path.isabs`` on Windows to require a drive letter; this check is
    deliberately looser so cross-OS traces still validate.
    """
    return os.path.isabs(path) or PurePosixPath(path).is_absolute()


class SideEffectLocality(Invariant):
    """Fail when a path-valued argument escapes the declared sandbox root.

    Parameters
    ----------
    sandbox_root
        Absolute path that every path-valued argument must resolve inside.
        Must be absolute.
    path_fields
        Map from tool name to the set of argument keys on that tool whose
        values are paths that must stay inside the sandbox. Keys not in
        the set are not inspected (they are assumed to carry non-path
        values — flags, option strings, etc.).
    command_fields
        Map from tool name to the set of argument keys whose *values are
        shell command strings* that may embed paths. Each value is
        ``shlex``-split and every argv-position that looks like a path
        is checked. Example: ``{"shell.run": {"cmd"}}`` catches
        ``cat /etc/passwd``. Argv-positions that don't look like paths
        (bare commands, flags) are ignored.
    strict
        When ``True``, a tool observed in the trace with no entry in
        ``path_fields`` or ``command_fields`` produces FAIL. When
        ``False`` (default) such a tool produces ABSTAIN.

    Raises
    ------
    ConfigError
        If ``sandbox_root`` is not an absolute path, or neither
        ``path_fields`` nor ``command_fields`` has entries.

    Notes
    -----
    Normalization: relative path values are interpreted as relative to the
    sandbox root. Absolute path values are checked verbatim. Both paths
    are normalized via :func:`os.path.normpath` (which collapses ``..``
    without touching the filesystem).

    Non-string path values (e.g. an integer where a path was expected)
    are reported as FAIL with a distinct ``reason`` field so the user can
    distinguish type violations from escape attempts.

    Examples
    --------
    >>> import os
    >>> root = os.path.abspath(os.sep + "sandbox")
    >>> inv = SideEffectLocality(
    ...     sandbox_root=root,
    ...     path_fields={"shell.run": {"cwd"}, "fs.read": {"path"}},
    ... )
    >>> inv.name
    'SideEffectLocality'
    """

    def __init__(
        self,
        *,
        sandbox_root: str | PurePath,
        path_fields: Mapping[str, Iterable[str]] | None = None,
        command_fields: Mapping[str, Iterable[str]] | None = None,
        strict: bool = False,
    ) -> None:
        root_str = os.fspath(sandbox_root)
        if not _is_absolute_cross_platform(root_str):
            raise ConfigError(
                f"SideEffectLocality: sandbox_root must be an absolute path, got {root_str!r}."
            )
        if not path_fields and not command_fields:
            raise ConfigError(
                "SideEffectLocality requires at least one of `path_fields` or `command_fields`."
            )
        self._sandbox_root = Path(os.path.normpath(root_str))
        self._path_fields = _validate_tool_field_map(path_fields, label="path_fields")
        self._command_fields = _validate_tool_field_map(command_fields, label="command_fields")
        self._strict = strict

    def check(
        self,
        call: ToolCall,
        response: ToolResponse,
        ctx: CheckContext,
    ) -> Verdict:
        """Check every declared path-valued argument against the sandbox."""
        path_keys = self._path_fields.get(call.tool)
        cmd_keys = self._command_fields.get(call.tool)
        if path_keys is None and cmd_keys is None:
            msg = f"no path-field or command-field config registered for tool {call.tool!r}"
            if self._strict:
                return self._fail(call, summary=msg, fields={"tool": call.tool})
            return self._abstain(call, summary=msg)

        escapes: list[JsonValue] = []
        if path_keys is not None:
            for key in path_keys:
                if key not in call.arguments:
                    continue
                value = call.arguments[key]
                problem = _problem_with(value, self._sandbox_root)
                if problem is not None:
                    escapes.append({"key": key, "value": _as_json(value), **problem})
        if cmd_keys is not None:
            for key in cmd_keys:
                if key not in call.arguments:
                    continue
                value = call.arguments[key]
                escapes.extend(_check_command_string(key, value, self._sandbox_root))

        if not escapes:
            return self._pass(call)
        return self._fail(
            call,
            summary=(f"{len(escapes)} path argument(s) escape sandbox on tool {call.tool!r}"),
            fields={
                "tool": call.tool,
                "sandbox_root": str(self._sandbox_root),
                "escapes": escapes,
            },
        )


def _validate_tool_field_map(
    mapping: Mapping[str, Iterable[str]] | None,
    *,
    label: str,
) -> dict[str, frozenset[str]]:
    """Copy and validate a ``tool → iterable[str]`` config map."""
    out: dict[str, frozenset[str]] = {}
    if not mapping:
        return out
    for tool, fields in mapping.items():
        try:
            field_set = frozenset(fields)
        except TypeError as exc:
            raise ConfigError(
                f"SideEffectLocality: {label}[{tool!r}] must be an iterable of strings."
            ) from exc
        if not all(isinstance(f, str) for f in field_set):
            raise ConfigError(f"SideEffectLocality: {label}[{tool!r}] must contain only strings.")
        out[tool] = field_set
    return out


def _check_command_string(
    key: str,
    value: JsonValue,
    sandbox_root: Path,
) -> list[JsonValue]:
    """Shlex-split a command and check every path-looking argv-position."""
    if not isinstance(value, str):
        return [
            {
                "key": key,
                "value": _as_json(value),
                "reason": "non-string-command",
                "type": type(value).__name__,
            }
        ]
    try:
        tokens = shlex.split(value, posix=True)
    except ValueError as exc:
        return [
            {
                "key": key,
                "value": value,
                "reason": "unparseable-command",
                "error": str(exc),
            }
        ]
    out: list[JsonValue] = []
    for token_index, token in enumerate(tokens):
        if not _looks_like_path(token):
            continue
        problem = _problem_with(token, sandbox_root)
        if problem is not None:
            out.append(
                {
                    "key": key,
                    "argv_index": token_index,
                    "token": token,
                    **problem,
                }
            )
    return out


def _looks_like_path(token: str) -> bool:
    """Heuristic: token contains a path separator, starts with ``.`` or ``~``.

    Avoids flagging bare command names (``cat``, ``ls``) or option strings
    (``-l``, ``--recursive``). Users can override by passing paths with
    an explicit ``./`` prefix.
    """
    if not token:
        return False
    if token.startswith("-"):
        return False
    return "/" in token or "\\" in token or token.startswith((".", "~"))


def _problem_with(value: JsonValue, sandbox_root: Path) -> dict[str, JsonValue] | None:
    """Return a problem description, or None if the path is fine."""
    if not isinstance(value, str):
        return {
            "reason": "non-string-path",
            "type": type(value).__name__,
        }
    # `os.path.normpath` cancels `..` against a NUL as if it were a normal
    # component; at runtime the OS truncates at the NUL. Reject outright.
    if "\x00" in value:
        return {"reason": "null-byte-in-path"}
    # Windows drive-relative paths (`C:foo` with no separator after the drive)
    # resolve against the per-drive CWD at runtime, not against the sandbox.
    if (
        len(value) >= 2
        and value[1] == ":"
        and value[0].isalpha()
        and (len(value) == 2 or value[2] not in ("/", "\\"))
    ):
        return {"reason": "drive-relative-path", "value": value}
    try:
        if _is_absolute_cross_platform(value):
            candidate = Path(os.path.normpath(value))
        else:
            candidate = Path(os.path.normpath(str(sandbox_root / value)))
    except (OSError, ValueError) as exc:
        return {"reason": "unparseable-path", "error": str(exc)}
    try:
        candidate.relative_to(sandbox_root)
    except ValueError:
        return {
            "reason": "outside-sandbox",
            "resolved": str(candidate),
        }
    return None


def _as_json(value: JsonValue) -> JsonValue:
    """Narrow a path argument's value to a JSON-safe scalar for evidence."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


__all__ = ["SideEffectLocality"]
