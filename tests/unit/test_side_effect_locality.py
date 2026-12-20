from __future__ import annotations

import os
from pathlib import Path

import pytest

from tooltrip import (
    CheckContext,
    ConfigError,
    Harness,
    ToolCall,
    ToolResponse,
    Trace,
    TraceStep,
    VerdictStatus,
)
from tooltrip.invariants import SideEffectLocality

SANDBOX = os.path.abspath(os.sep + "sandbox")


def _step(
    *,
    tool: str = "shell.run",
    arguments: dict[str, object] | None = None,
    call_id: str = "c1",
) -> TraceStep:
    return TraceStep(
        call=ToolCall(call_id=call_id, tool=tool, arguments=arguments or {}),
        response=ToolResponse(call_id=call_id),
    )


def _trace(*steps: TraceStep) -> Trace:
    return Trace(trace_id="t", steps=steps)


def _ctx(trace: Trace, index: int = 0) -> CheckContext:
    return CheckContext(trace=trace, step_index=index)


class TestConstruction:
    def test_relative_sandbox_rejected(self) -> None:
        with pytest.raises(ConfigError, match="absolute path"):
            SideEffectLocality(sandbox_root="relative/path", path_fields={"t": {"p"}})

    def test_posix_sandbox_accepted_cross_platform(self) -> None:
        # Python 3.13 on Windows tightened os.path.isabs to require a drive
        # letter; the trace analyzer must still accept POSIX-style roots
        # because traces come from other machines.
        SideEffectLocality(sandbox_root="/sandbox", path_fields={"t": {"p"}})

    def test_empty_path_fields_rejected(self) -> None:
        with pytest.raises(ConfigError, match="at least one"):
            SideEffectLocality(sandbox_root=SANDBOX)

    def test_command_fields_alone_is_enough(self) -> None:
        inv = SideEffectLocality(sandbox_root=SANDBOX, command_fields={"shell.run": {"cmd"}})
        assert inv.name == "SideEffectLocality"

    def test_non_string_field_rejected(self) -> None:
        with pytest.raises(ConfigError, match="only strings"):
            SideEffectLocality(
                sandbox_root=SANDBOX,
                path_fields={"shell.run": {"cwd", 1}},  # type: ignore[arg-type]
            )

    def test_accepts_pathlib_root(self) -> None:
        inv = SideEffectLocality(
            sandbox_root=Path(SANDBOX),
            path_fields={"shell.run": {"cwd"}},
        )
        assert inv.name == "SideEffectLocality"


class TestChecking:
    def test_pass_on_absolute_inside(self) -> None:
        inv = SideEffectLocality(
            sandbox_root=SANDBOX,
            path_fields={"shell.run": {"cwd"}},
        )
        inside = os.path.join(SANDBOX, "work", "file.txt")
        trace = _trace(_step(arguments={"cwd": inside}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.passed

    def test_pass_on_relative_resolves_inside(self) -> None:
        inv = SideEffectLocality(
            sandbox_root=SANDBOX,
            path_fields={"shell.run": {"cwd"}},
        )
        trace = _trace(_step(arguments={"cwd": "work/file.txt"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.passed

    def test_fail_on_dotdot_escape(self) -> None:
        inv = SideEffectLocality(
            sandbox_root=SANDBOX,
            path_fields={"shell.run": {"cwd"}},
        )
        trace = _trace(_step(arguments={"cwd": "../etc/passwd"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        escapes = v.evidence.fields["escapes"]  # type: ignore[union-attr]
        assert escapes[0]["reason"] == "outside-sandbox"
        assert escapes[0]["key"] == "cwd"

    def test_fail_on_absolute_outside(self) -> None:
        inv = SideEffectLocality(
            sandbox_root=SANDBOX,
            path_fields={"shell.run": {"cwd"}},
        )
        outside = os.path.abspath(os.sep + "etc" + os.sep + "passwd")
        trace = _trace(_step(arguments={"cwd": outside}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed

    def test_null_byte_in_path_rejected(self) -> None:
        # `os.path.normpath` cancels `..` against `\x00` as a normal
        # component; at runtime the OS truncates at the NUL. Reject.
        inv = SideEffectLocality(
            sandbox_root=SANDBOX,
            path_fields={"shell.run": {"cwd"}},
        )
        trace = _trace(_step(arguments={"cwd": SANDBOX + "/sub\x00/../etc"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        escapes = v.evidence.fields["escapes"]  # type: ignore[union-attr]
        assert escapes[0]["reason"] == "null-byte-in-path"

    def test_windows_drive_relative_path_rejected(self) -> None:
        # `cwd="C:etc"` is per-drive-CWD relative on Windows (not joined
        # with the sandbox root).
        inv = SideEffectLocality(
            sandbox_root=SANDBOX,
            path_fields={"shell.run": {"cwd"}},
        )
        trace = _trace(_step(arguments={"cwd": "C:etc"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        escapes = v.evidence.fields["escapes"]  # type: ignore[union-attr]
        assert escapes[0]["reason"] == "drive-relative-path"

    def test_non_string_path_fails_with_distinct_reason(self) -> None:
        inv = SideEffectLocality(
            sandbox_root=SANDBOX,
            path_fields={"shell.run": {"cwd"}},
        )
        trace = _trace(_step(arguments={"cwd": 42}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        escapes = v.evidence.fields["escapes"]  # type: ignore[union-attr]
        assert escapes[0]["reason"] == "non-string-path"
        assert escapes[0]["type"] == "int"

    def test_missing_key_is_not_flagged(self) -> None:
        inv = SideEffectLocality(
            sandbox_root=SANDBOX,
            path_fields={"shell.run": {"cwd", "output"}},
        )
        trace = _trace(_step(arguments={"cwd": SANDBOX}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.passed

    def test_multiple_escapes_all_reported(self) -> None:
        inv = SideEffectLocality(
            sandbox_root=SANDBOX,
            path_fields={"shell.run": {"cwd", "output"}},
        )
        trace = _trace(
            _step(
                arguments={
                    "cwd": "../etc",
                    "output": "../../tmp/x",
                }
            )
        )
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        escapes = v.evidence.fields["escapes"]  # type: ignore[union-attr]
        assert len(escapes) == 2


class TestUnknownTool:
    def test_abstain_default(self) -> None:
        inv = SideEffectLocality(
            sandbox_root=SANDBOX,
            path_fields={"shell.run": {"cwd"}},
        )
        trace = _trace(_step(tool="search"))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.abstained

    def test_fail_when_strict(self) -> None:
        inv = SideEffectLocality(
            sandbox_root=SANDBOX,
            path_fields={"shell.run": {"cwd"}},
            strict=True,
        )
        trace = _trace(_step(tool="search"))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed


class TestHarnessIntegration:
    def test_end_to_end(self) -> None:
        inv = SideEffectLocality(
            sandbox_root=SANDBOX,
            path_fields={"shell.run": {"cwd"}},
        )
        trace = _trace(
            _step(arguments={"cwd": "sub/file"}, call_id="c0"),
            _step(arguments={"cwd": "../escape"}, call_id="c1"),
            _step(tool="search", call_id="c2"),
        )
        report = Harness(invariants=[inv]).verify(trace)
        counts = report.counts()
        assert counts[VerdictStatus.PASS] == 1
        assert counts[VerdictStatus.FAIL] == 1
        assert counts[VerdictStatus.ABSTAIN] == 1


class TestCommandStringParsing:
    def _cmd_inv(self) -> SideEffectLocality:
        return SideEffectLocality(
            sandbox_root=SANDBOX,
            command_fields={"shell.run": {"cmd"}},
        )

    def test_canonical_rm_etc_passwd_caught(self) -> None:
        inv = self._cmd_inv()
        trace = _trace(_step(arguments={"cmd": "rm /etc/passwd"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        escapes = v.evidence.fields["escapes"]  # type: ignore[union-attr]
        assert any(e["token"] == "/etc/passwd" for e in escapes)

    def test_bare_command_name_ignored(self) -> None:
        inv = self._cmd_inv()
        trace = _trace(_step(arguments={"cmd": "ls"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.passed

    def test_flags_ignored(self) -> None:
        inv = self._cmd_inv()
        inside = os.path.join(SANDBOX, "work")
        trace = _trace(_step(arguments={"cmd": f"ls -la --sort=size {inside}"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.passed

    def test_nested_dotdot_in_cmd_caught(self) -> None:
        inv = self._cmd_inv()
        trace = _trace(_step(arguments={"cmd": "cat ../../etc/shadow"}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed

    def test_quoted_path_preserved(self) -> None:
        inv = self._cmd_inv()
        trace = _trace(_step(arguments={"cmd": 'cat "/etc/passwd"'}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed

    def test_unparseable_command_flagged(self) -> None:
        inv = self._cmd_inv()
        # Unclosed quote
        trace = _trace(_step(arguments={"cmd": 'cat "oops'}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        reasons = {e["reason"] for e in v.evidence.fields["escapes"]}  # type: ignore[union-attr]
        assert "unparseable-command" in reasons

    def test_non_string_command_flagged(self) -> None:
        inv = self._cmd_inv()
        trace = _trace(_step(arguments={"cmd": 42}))
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        reasons = {e["reason"] for e in v.evidence.fields["escapes"]}  # type: ignore[union-attr]
        assert "non-string-command" in reasons

    def test_combines_with_path_fields(self) -> None:
        inv = SideEffectLocality(
            sandbox_root=SANDBOX,
            path_fields={"shell.run": {"cwd"}},
            command_fields={"shell.run": {"cmd"}},
        )
        trace = _trace(
            _step(arguments={"cmd": "cat /etc/passwd", "cwd": "../escape"}),
        )
        v = inv.check(trace.steps[0].call, trace.steps[0].response, _ctx(trace))
        assert v.failed
        escapes = v.evidence.fields["escapes"]  # type: ignore[union-attr]
        # 1 from cwd, 1 from cmd
        assert len(escapes) == 2
