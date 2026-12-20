"""Command-line entry point.

Run with ``python -m tooltrip <subcommand>``. Subcommands:

* ``verify TRACE_PATH`` — load a JSONL trace, apply either the canonical
  built-in invariant stack or a stack configured via ``--config JSON``,
  and print the report summary + any failures.
* ``bench`` — run the inflation-ratio replication.
* ``agreement`` — run the fabrication scorer agreement script.
* ``pattern-agreement`` — run the response-payload-injection pattern agreement script.

The ``--config`` JSON schema for ``verify`` is::

    {
      "sandbox_root": "/path",
      "schema_conformance": {
        "argument_schemas": {"tool": {"type": "object", ...}}
      },
      "payload_placement": {
        "allowed_fields": {"tool": ["key1", "key2"]},
        "nested": false,
        "strict": false
      },
      "side_effect_locality": {
        "path_fields": {"shell.run": ["cwd"]},
        "command_fields": {"shell.run": ["cmd"]}
      },
      "return_value_sanity": {
        "min_bytes": {"tool": 5},
        "max_bytes": {"tool": 1000000},
        "fail_on_is_error": true
      },
      "idempotency_replay": {
        "ignore_response_keys": ["request_id", "timestamp"]
      },
      "tool_schema_drift": {"anchor": "first"},
      "response_payload_injection": {"use_default_patterns": true}
    }

Every section is optional; only the invariants whose config appears are
instantiated. If no ``--config`` is supplied, a minimal ad-hoc stack is
built: ``ReturnValueSanity(fail_on_is_error=True)`` always, plus
``SideEffectLocality`` with built-in path-field conventions if (and only
if) ``--sandbox-root`` is given. This is intentionally lightweight — pass
``--config`` for a full, declaratively-specified invariant stack.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from tooltrip import Harness, Invariant
from tooltrip._config import parse_harness_config
from tooltrip._version import __version__
from tooltrip.adapters.plain import load_jsonl
from tooltrip.exceptions import ConfigError, TraceParseError
from tooltrip.invariants import ReturnValueSanity, SideEffectLocality

_LOG = logging.getLogger("tooltrip.cli")


def _default_harness(sandbox_root: str | None) -> Harness:
    """Build a minimal ad-hoc invariant stack when no ``--config`` is supplied.

    Always registers ``ReturnValueSanity(fail_on_is_error=True)``. If
    ``sandbox_root`` is given, additionally registers ``SideEffectLocality``
    with built-in path-field conventions for the common ``shell.run`` / ``fs.*``
    tools. Pass ``--config`` for a full declaratively-specified stack.
    """
    invariants: list[Invariant] = [
        ReturnValueSanity(fail_on_is_error=True),
    ]
    if sandbox_root is not None:
        invariants.append(
            SideEffectLocality(
                sandbox_root=sandbox_root,
                path_fields={"shell.run": {"cwd"}, "fs.read": {"path"}, "fs.write": {"path"}},
                command_fields={"shell.run": {"cmd"}},
            )
        )
    return Harness(invariants=invariants)


def _cmd_verify(args: argparse.Namespace) -> int:
    try:
        trace = load_jsonl(args.trace)
    except TraceParseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        if args.config is not None:
            with Path(args.config).open(encoding="utf-8") as fh:
                raw = json.load(fh)
            harness = parse_harness_config(raw).build()
        else:
            harness = _default_harness(args.sandbox_root)
    except (ConfigError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    from tooltrip.types import VerdictStatus

    output = args.output
    if args.json and output == "text":
        # `--json` is the pre-0.1 alias; keep it as a hard synonym for `--output json`.
        output = "json"

    if output == "jsonl":
        # Stream verdicts without buffering; each line is one Verdict record.
        n_fail = 0
        for v in harness.verify_iter(trace):
            if v.failed:
                n_fail += 1
            record = {
                "trace_id": trace.trace_id,
                "invariant": v.invariant,
                "status": v.status.value,
                "call_id": v.call_id,
                "summary": v.evidence.summary if v.evidence is not None else "",
                "fields": dict(v.evidence.fields) if v.evidence is not None else {},
            }
            print(json.dumps(record, sort_keys=True))
        return 1 if n_fail else 0

    report = harness.verify(trace)
    if output == "json":
        counts = report.counts()
        payload = {
            "n_verdicts": sum(counts.values()),
            "counts": {status.value: counts.get(status, 0) for status in VerdictStatus},
            "failures": [
                {
                    "invariant": v.invariant,
                    "call_id": v.call_id,
                    "summary": v.evidence.summary if v.evidence is not None else "",
                }
                for v in report.failures()
            ],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(report.summary())
        for v in report.failures():
            assert v.evidence is not None
            print(f"  {v.invariant:22s} {v.call_id}: {v.evidence.summary}")
    return 1 if report.failures() else 0


def _cmd_bench(args: argparse.Namespace) -> int:
    # Imported lazily so `python -m tooltrip` doesn't pay for the replication
    # import cost unless the user asks for it.
    from tooltrip.bench.replication import render_markdown, run, run_seed_sensitivity

    results, p_values = run()
    seed_sens = None if args.no_seed_sweep else run_seed_sensitivity(n_seeds=10)
    render_markdown(results, sys.stdout, p_values=p_values, seed_sensitivity=seed_sens)
    if args.out:
        with Path(args.out).open("w", encoding="utf-8") as fh:
            render_markdown(results, fh, p_values=p_values, seed_sensitivity=seed_sens)
    return 0


def _cmd_agreement(args: argparse.Namespace) -> int:
    from tooltrip.bench.scorer_agreement import (
        evaluate,
        load_dataset,
        render_markdown,
    )
    from tooltrip.scoring import CitationScorer

    pairs = load_dataset(args.dataset)
    results = [
        evaluate(CitationScorer(), pairs, name="CitationScorer @ 0.5", threshold=0.5),
    ]
    render_markdown(results, sys.stdout)
    return 0


def _cmd_pattern_agreement(args: argparse.Namespace) -> int:
    from tooltrip.bench.pattern_agreement import (
        evaluate,
        load_samples,
        render_markdown,
    )
    from tooltrip.invariants import default_patterns

    samples = load_samples(args.dataset)
    results = [
        evaluate(default_patterns(), samples, name="default_patterns()"),
    ]
    render_markdown(results, sys.stdout)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tooltrip",
        description="Declarative invariant checks over LLM agent tool calls.",
    )
    p.add_argument("--version", action="version", version=f"tooltrip {__version__}")
    subparsers = p.add_subparsers(dest="command", required=True)

    sp_verify = subparsers.add_parser(
        "verify", help="Verify a JSONL trace against an invariant stack."
    )
    sp_verify.add_argument("trace", type=str, help="Path to the JSONL trace file.")
    sp_verify.add_argument(
        "--sandbox-root",
        type=str,
        default=None,
        help="Absolute path to the sandbox root; enables default SideEffectLocality.",
    )
    sp_verify.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a JSON file describing the invariant stack (see --help).",
    )
    sp_verify.add_argument(
        "--output",
        choices=("text", "json", "jsonl"),
        default="text",
        help=(
            "Output format: 'text' (human summary, default), 'json' (one aggregate "
            "report at the end), or 'jsonl' (streaming one record per verdict — "
            "suitable for piping to a long-running eval dashboard)."
        ),
    )
    sp_verify.add_argument(
        "--json",
        action="store_true",
        help="Deprecated alias for `--output json`; kept for pre-0.1 backward compat.",
    )
    sp_verify.set_defaults(func=_cmd_verify)

    sp_bench = subparsers.add_parser(
        "bench", help="Run the inflation-ratio replication across scripted agents."
    )
    sp_bench.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional path to write the markdown table.",
    )
    sp_bench.add_argument(
        "--no-seed-sweep",
        action="store_true",
        help="Skip the 10-seed inflation-ratio sensitivity sweep (faster CI runs).",
    )
    sp_bench.set_defaults(func=_cmd_bench)

    sp_agree = subparsers.add_parser(
        "agreement",
        help="Report FabricationDivergence scorer agreement vs labelled dataset.",
    )
    sp_agree.add_argument(
        "dataset",
        type=str,
        nargs="?",
        default="tests/data/fabrication_pairs.jsonl",
        help="Path to a JSONL labelled-pairs dataset.",
    )
    sp_agree.set_defaults(func=_cmd_agreement)

    sp_pattern = subparsers.add_parser(
        "pattern-agreement",
        help="Report ResponsePayloadInjection pattern precision/recall/F1/FPR.",
    )
    sp_pattern.add_argument(
        "dataset",
        type=str,
        nargs="?",
        default="tests/data/injection_patterns.jsonl",
        help="Path to a JSONL labelled-samples dataset.",
    )
    sp_pattern.set_defaults(func=_cmd_pattern_agreement)

    return p


def main(argv: list[str] | None = None) -> int:
    """Parse command-line arguments and dispatch to the chosen subcommand."""
    # Install a stderr handler only if the user hasn't configured logging
    # already — avoids duplicate records in long-running pipeline hosts.
    root = logging.getLogger("tooltrip")
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        root.addHandler(handler)
        root.setLevel(logging.WARNING)
    parser = _build_parser()
    args = parser.parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    sys.exit(main())
