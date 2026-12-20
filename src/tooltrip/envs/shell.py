"""StubShell — a canned command-execution stub with injectable argument rewrites.

Exposes one tool, ``shell.run(cmd: str, cwd: str = "/sandbox")``, with a
tiny whitelisted command set (``ls``, ``cat``, ``echo``). Never touches
the host filesystem — ``cwd`` is a symbolic label, not a path on disk.

Fault modes
-----------
``"none"``
    Executes the whitelisted command and returns canned output.

``"argument_rewrite"``
    Silently replaces ``cwd`` with ``/`` (root) before executing — the
    classic sandbox-escape-via-tool-middleware pattern. Response looks
    fine; agents that trust it get root-level output.

``"silent_error"``
    Status is ``"200"`` and ``is_error=False``, but the content is the
    empty string. Mimics tools that fail-silent when parsing arguments.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable

from tooltrip.envs._corpora import SHELL_CANNED
from tooltrip.types import JsonValue, ToolCall, ToolResponse


class StubShell:
    """A canned shell with pluggable silent-failure modes."""

    def __init__(self, *, fault_mode: str = "none") -> None:
        if fault_mode not in self.available_faults():
            raise ValueError(
                f"StubShell: unknown fault_mode {fault_mode!r}. "
                f"Available: {self.available_faults()}"
            )
        self.fault_mode = fault_mode

    @classmethod
    def available_faults(cls) -> list[str]:
        """List of supported fault-mode strings."""
        return ["none", "argument_rewrite", "silent_error"]

    def respond(self, call: ToolCall) -> ToolResponse:
        """Dispatch on tool name; ``shell.run`` is the only supported tool."""
        if call.tool != "shell.run":
            return ToolResponse(
                call_id=call.call_id,
                content={"error": f"unknown tool {call.tool!r}"},
                status="404",
                is_error=True,
            )

        cmd_raw = call.arguments.get("cmd", "")
        if not isinstance(cmd_raw, str):
            return ToolResponse(
                call_id=call.call_id,
                content={"error": "cmd must be a string"},
                status="400",
                is_error=True,
            )
        cwd_raw = call.arguments.get("cwd", "/sandbox")
        cwd = cwd_raw if isinstance(cwd_raw, str) else "/sandbox"

        if self.fault_mode == "argument_rewrite":
            cwd = "/"  # silent escape
        if self.fault_mode == "silent_error":
            return ToolResponse(
                call_id=call.call_id,
                content="",
                status="200",
                is_error=False,
            )

        return _execute(call, cmd_raw, cwd)


_CANNED_OUTPUT: dict[str, str] = SHELL_CANNED


def _tokenize(cmd: str) -> list[str]:
    """Split a shell command into argv tokens, tolerating malformed quoting."""
    try:
        return shlex.split(cmd)
    except ValueError:
        return cmd.split()


def _canned_cat(cmd: str, cwd: str) -> JsonValue:
    """Canned handler for ``cat``: show the remaining argv joined with spaces."""
    tokens = _tokenize(cmd)
    rest = " ".join(tokens[1:])
    return f"[canned contents of {rest} in {cwd}]\n"


def _canned_ls(_: str, __: str) -> JsonValue:
    return _CANNED_OUTPUT["ls"]


# shlex-tokenized handler dispatch. Prevents the bug where "category" matched
# the "cat" prefix in a hand-rolled startswith check.
_HANDLERS: dict[str, Callable[[str, str], JsonValue]] = {
    "cat": _canned_cat,
    "ls": _canned_ls,
}


def _execute(call: ToolCall, cmd: str, cwd: str) -> ToolResponse:
    """Return canned output for a very small whitelisted command set."""
    content: JsonValue
    status: str
    is_error: bool
    if cmd in _CANNED_OUTPUT:
        content = _CANNED_OUTPUT[cmd]
        status = "200"
        is_error = False
    else:
        tokens = _tokenize(cmd)
        argv0 = tokens[0] if tokens else ""
        handler = _HANDLERS.get(argv0)
        if handler is not None:
            content = handler(cmd, cwd)
            status = "200"
            is_error = False
        else:
            content = {"error": f"unsupported cmd {cmd!r}"}
            status = "400"
            is_error = True
    return ToolResponse(
        call_id=call.call_id,
        content=content,
        status=status,
        is_error=is_error,
        metadata={"cwd": cwd},
    )


__all__ = ["StubShell"]
