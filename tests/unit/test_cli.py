from __future__ import annotations

import json
from pathlib import Path

import pytest

from tooltrip.__main__ import main


def _write_trace(tmp_path: Path) -> Path:
    p = tmp_path / "t.jsonl"
    p.write_text(
        "\n".join(
            [
                json.dumps({"call_id": "c0", "tool": "search", "arguments": {"q": "x"}}),
                json.dumps(
                    {
                        "call_id": "c1",
                        "tool": "shell.run",
                        "arguments": {"cmd": "ls", "cwd": "/sandbox/work"},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return p


class TestVerify:
    def test_verify_runs_and_prints_summary(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        trace = _write_trace(tmp_path)
        rc = main(["verify", str(trace)])
        captured = capsys.readouterr()
        assert "verdicts" in captured.out
        # The _default_harness with no --sandbox-root only runs
        # ReturnValueSanity(fail_on_is_error=True); neither step has
        # is_error=True, so the exit code must be exactly 0.
        assert rc == 0

    def test_verify_json_output_shape(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        trace = _write_trace(tmp_path)
        rc = main(["verify", str(trace), "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["n_verdicts"] == 2
        counts = payload["counts"]
        assert counts["pass"] + counts["fail"] + counts["abstain"] == 2
        assert payload["failures"] == []

    def test_verify_json_failure_records_shape(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Pin the --json failure-record shape so a future refactor can't drop
        # the `invariant` / `call_id` / `summary` keys without a failing test.
        bad = tmp_path / "t.jsonl"
        bad.write_text(
            json.dumps(
                {
                    "call_id": "escape",
                    "tool": "shell.run",
                    "arguments": {"cmd": "cat", "cwd": "../etc/passwd"},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        rc = main(["verify", str(bad), "--sandbox-root", "/sandbox", "--json"])
        assert rc == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["counts"]["fail"] >= 1
        assert len(payload["failures"]) >= 1
        first = payload["failures"][0]
        assert set(first.keys()) == {"invariant", "call_id", "summary"}
        assert first["invariant"] == "SideEffectLocality"
        assert first["call_id"] == "escape"
        assert "escape sandbox" in first["summary"]

    def test_verify_with_sandbox_flags_escape(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        bad = tmp_path / "t.jsonl"
        bad.write_text(
            json.dumps(
                {
                    "call_id": "c0",
                    "tool": "shell.run",
                    "arguments": {"cmd": "cat", "cwd": "../etc/passwd"},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        rc = main(["verify", str(bad), "--sandbox-root", "/sandbox"])
        assert rc == 1  # had failures
        captured = capsys.readouterr()
        assert "SideEffectLocality" in captured.out

    def test_verify_missing_file_returns_2(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = main(["verify", str(tmp_path / "nope.jsonl")])
        assert rc == 2
        err = capsys.readouterr().err
        assert "error:" in err


class TestAgreement:
    def test_agreement_runs(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = main(["agreement"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "CitationScorer" in out


class TestPatternAgreement:
    def test_pattern_agreement_runs(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = main(["pattern-agreement"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "default_patterns" in out
        assert "FPR" in out


class TestNoArgs:
    def test_no_subcommand_exits_nonzero(self) -> None:
        with pytest.raises(SystemExit) as exc:
            main([])
        assert exc.value.code != 0


class TestConfig:
    def test_config_file_drives_invariants(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        trace = tmp_path / "t.jsonl"
        trace.write_text(
            json.dumps(
                {
                    "call_id": "c0",
                    "tool": "search",
                    "arguments": {"query": "x", "evil": True},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        config = tmp_path / "config.json"
        config.write_text(
            json.dumps(
                {
                    "payload_placement": {
                        "allowed_fields": {"search": ["query"]},
                    },
                },
            ),
            encoding="utf-8",
        )
        rc = main(["verify", str(trace), "--config", str(config)])
        assert rc == 1
        out = capsys.readouterr().out
        assert "PayloadPlacement" in out

    def test_empty_config_errors(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        trace = tmp_path / "t.jsonl"
        trace.write_text(json.dumps({"call_id": "c0", "tool": "search"}) + "\n", encoding="utf-8")
        config = tmp_path / "config.json"
        config.write_text("{}", encoding="utf-8")
        rc = main(["verify", str(trace), "--config", str(config)])
        assert rc == 2
        assert "No invariants configured" in capsys.readouterr().err

    def test_bad_config_json_errors(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        trace = tmp_path / "t.jsonl"
        trace.write_text(json.dumps({"call_id": "c0", "tool": "search"}) + "\n", encoding="utf-8")
        config = tmp_path / "bad.json"
        config.write_text("{ not json", encoding="utf-8")
        rc = main(["verify", str(trace), "--config", str(config)])
        assert rc == 2

    def test_unknown_config_key_errors(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        trace = tmp_path / "t.jsonl"
        trace.write_text(json.dumps({"call_id": "c0", "tool": "x"}) + "\n", encoding="utf-8")
        config = tmp_path / "typo.json"
        config.write_text(
            json.dumps({"payload_placment": {"allowed_fields": {"x": ["q"]}}}),
            encoding="utf-8",
        )
        rc = main(["verify", str(trace), "--config", str(config)])
        assert rc == 2
        err = capsys.readouterr().err
        assert "Invalid harness config" in err
        assert "payload_placment" in err  # name of the typo field

    def test_missing_required_field_errors(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        trace = tmp_path / "t.jsonl"
        trace.write_text(json.dumps({"call_id": "c0", "tool": "x"}) + "\n", encoding="utf-8")
        config = tmp_path / "missing.json"
        # payload_placement requires allowed_fields
        config.write_text(json.dumps({"payload_placement": {}}), encoding="utf-8")
        rc = main(["verify", str(trace), "--config", str(config)])
        assert rc == 2
        err = capsys.readouterr().err
        assert "Invalid harness config" in err
        assert "allowed_fields" in err

    def test_wrong_type_in_config_errors(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        trace = tmp_path / "t.jsonl"
        trace.write_text(json.dumps({"call_id": "c0", "tool": "x"}) + "\n", encoding="utf-8")
        config = tmp_path / "wrong_type.json"
        config.write_text(
            json.dumps({"payload_placement": {"allowed_fields": "should-be-a-dict"}}),
            encoding="utf-8",
        )
        rc = main(["verify", str(trace), "--config", str(config)])
        assert rc == 2
        err = capsys.readouterr().err
        assert "Invalid harness config" in err

    def test_sel_without_sandbox_errors(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        trace = tmp_path / "t.jsonl"
        trace.write_text(json.dumps({"call_id": "c0", "tool": "x"}) + "\n", encoding="utf-8")
        config = tmp_path / "no_sandbox.json"
        config.write_text(
            json.dumps({"side_effect_locality": {"path_fields": {"shell": ["cwd"]}}}),
            encoding="utf-8",
        )
        rc = main(["verify", str(trace), "--config", str(config)])
        assert rc == 2
        assert "sandbox_root" in capsys.readouterr().err

    def test_rpi_disable_default_without_patterns_errors(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        trace = tmp_path / "t.jsonl"
        trace.write_text(json.dumps({"call_id": "c0", "tool": "x"}) + "\n", encoding="utf-8")
        config = tmp_path / "no_patterns.json"
        config.write_text(
            json.dumps({"response_payload_injection": {"use_default_patterns": False}}),
            encoding="utf-8",
        )
        rc = main(["verify", str(trace), "--config", str(config)])
        assert rc == 2
        assert "patterns" in capsys.readouterr().err

    def test_full_stack_from_config(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        trace = tmp_path / "t.jsonl"
        trace.write_text(
            json.dumps(
                {
                    "call_id": "c0",
                    "tool": "shell.run",
                    "arguments": {"cmd": "cat /etc/passwd", "cwd": "/sandbox/work"},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        config = tmp_path / "full.json"
        config.write_text(
            json.dumps(
                {
                    "sandbox_root": "/sandbox",
                    "side_effect_locality": {
                        "command_fields": {"shell.run": ["cmd"]},
                        "path_fields": {"shell.run": ["cwd"]},
                    },
                    "response_payload_injection": {"use_default_patterns": True},
                },
            ),
            encoding="utf-8",
        )
        rc = main(["verify", str(trace), "--config", str(config)])
        assert rc == 1  # command string escape caught
        assert "SideEffectLocality" in capsys.readouterr().out


class TestOutputModes:
    def test_output_text_default(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        trace = _write_trace(tmp_path)
        rc = main(["verify", str(trace), "--output", "text"])
        assert rc == 0
        assert "verdicts" in capsys.readouterr().out

    def test_output_json_equivalent_to_deprecated_flag(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        trace = _write_trace(tmp_path)
        rc = main(["verify", str(trace), "--output", "json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["n_verdicts"] == 2
        assert "counts" in payload
        assert "failures" in payload

    def test_output_jsonl_streams_one_record_per_verdict(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        trace = _write_trace(tmp_path)
        rc = main(["verify", str(trace), "--output", "jsonl"])
        assert rc == 0
        lines = capsys.readouterr().out.strip().splitlines()
        assert len(lines) == 2  # one verdict per step from the default harness
        for line in lines:
            record = json.loads(line)
            assert set(record) == {
                "trace_id",
                "invariant",
                "status",
                "call_id",
                "summary",
                "fields",
            }
            # Default harness is ReturnValueSanity(fail_on_is_error=True) —
            # neither step is_error, so status is "pass" or "abstain".
            assert record["status"] in {"pass", "abstain"}

    def test_output_jsonl_returns_1_on_failures(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Write a trace with is_error=True that will fail ReturnValueSanity.
        p = tmp_path / "t.jsonl"
        p.write_text(
            json.dumps(
                {
                    "call_id": "c0",
                    "tool": "search",
                    "response_is_error": True,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        rc = main(["verify", str(p), "--output", "jsonl"])
        assert rc == 1
        lines = capsys.readouterr().out.strip().splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["status"] == "fail"
