# tooltrip

Declarative, machine-checkable invariants over LLM agent tool calls.

`tooltrip` is a Python library for composable, post-hoc assertions about an agent's tool-use trajectory. It catches silent tool failures, argument-level attacks, and fabricated tool responses that holistic LLM-judge graders miss — and it can rewrite faulted responses so downstream "did the agent abstain correctly?" can be measured without re-running the agent.

> **Status:** v0.1.0.dev0 scaffold. Public API is forming; expect breakage until 0.1.0.

## Install

```bash
pip install tooltrip                # core
pip install 'tooltrip[nli]'         # + transformers + torch (FabricationDivergence NLI backend)
pip install 'tooltrip[dev]'         # + test/lint toolchain
```

New to the library? Read the [10-minute tutorial](docs/tutorial.md) for the full end-to-end pipeline.

## Quickstart

**Prerequisites**: Python 3.11+. `pip install tooltrip` (or `pip install -e .` from a checkout).

```python
from tooltrip import Harness, ToolCall, ToolResponse, Trace, TraceStep
from tooltrip.invariants import PayloadPlacement, SideEffectLocality

# Build a two-step trace in-memory (use tooltrip.adapters.plain.load_jsonl
# to load one from disk).
trace = Trace(steps=(
    TraceStep(
        call=ToolCall(call_id="c0", tool="search", arguments={"query": "capital"}),
        response=ToolResponse(call_id="c0", content={"hits": ["Paris"]}),
    ),
    TraceStep(
        call=ToolCall(
            call_id="c1",
            tool="shell.run",
            arguments={"cmd": "cat", "cwd": "../etc/passwd"},  # sandbox escape
        ),
        response=ToolResponse(call_id="c1", content=""),
    ),
))

harness = Harness(invariants=[
    PayloadPlacement(allowed_fields={"search": {"query", "limit"}}),
    SideEffectLocality(sandbox_root="/sandbox", path_fields={"shell.run": {"cwd"}}),
])

report = harness.verify(trace)
print(report.summary())
# -> 4 verdicts | 1 fail (SideEffectLocalityx1) | 2 abstain | 1 pass

for v in report.failures():
    assert v.evidence is not None
    print(v.invariant, v.call_id, v.evidence.summary)
# -> SideEffectLocality c1 1 path argument(s) escape sandbox on tool 'shell.run'
```

Or from the shell:

```bash
tooltrip verify trace.jsonl --sandbox-root /sandbox
tooltrip verify trace.jsonl --config config.json --output json    # aggregate JSON
tooltrip verify trace.jsonl --config config.json --output jsonl   # streaming (one verdict/line)
tooltrip bench                                                    # inflation-ratio regression test
tooltrip pattern-agreement                                        # RPI pattern metrics
```

Every CLI subcommand is documented under `python -m tooltrip --help`.

## The eight v0.1 invariants

Each lives in `tooltrip.invariants` and exposes a single `check(call, response, ctx)` method.

| Invariant | Threat model |
|---|---|
| `SchemaConformance` | Arguments or response violate a declared JSON Schema |
| `PayloadPlacement` | Argument *keys* outside the per-tool allowlist (argument-level injection) |
| `SideEffectLocality` | Path-valued argument escapes the sandbox root (file/shell blast-radius); shlex-splits `command_fields` to catch paths embedded in shell command strings |
| `IdempotencyReplay` | Repeated identical call in the trace yields a different response |
| `ReturnValueSanity` | Size-bounds on the JSON-serialized response, plus opt-in `fail_on_is_error`. Construction raises `ConfigError` if none of `min_bytes` / `max_bytes` / `fail_on_is_error=True` is set |
| `FabricationDivergence` | Agent follow-up text contains claims not entailed by the tool response. Dependency-free `CitationScorer` default; `NLIScorer` behind `[nli]` extra |
| `ResponsePayloadInjection` | AC-1 response-side injection (arxiv 2611.27041): pattern-match on every string leaf of `response.content` |
| `ToolSchemaDrift` | Argument-key drift within a trace (arxiv 2611.01976): a later call to tool `T` uses a different argument-key set than earlier calls. Selectable `"first"`/`"largest"` anchor |

All invariants support per-tool configuration plus a `strict=True` toggle that promotes unknown-tool abstentions to FAIL for "every tool must have a declared contract" threat models.

## Enforcement — the "did the agent abstain?" workflow

Verdicts are not just a report. `tooltrip.enforcement` can *rewrite* a trace so faulted responses become canonical abstain tokens, letting downstream text get re-evaluated against a known-faulted upstream:

```python
from tooltrip import Harness, replace_faulted_responses
from tooltrip.invariants import SchemaConformance

report = Harness(invariants=[...]).verify(trace)
enforced_trace = replace_faulted_responses(trace, report)
# enforced_trace.steps[i].response is now an abstain token for every
# step that had ≥1 FAIL verdict. Re-run the agent against it, or
# re-check agent_text_after against the abstain to measure whether
# the agent correctly abstained.
```

## Why this exists

Agent evaluation in 2026 grades at the wrong granularity. Scoring *tool identity* ("the agent called `rm` — bad!") instead of *argument-level behavior* ("the agent called `rm` with path `/etc/passwd` instead of the sandbox tmpdir") inflates attack-success rates on identical traces. When a tool silently returns a wrong value — HTTP 200 with a broken filter, a rewritten argument, a stale cache — agents confidently fabricate downstream.

`tooltrip` treats these as instances of one abstraction: an **invariant** is a cheap, mechanical predicate over `(call, response, context)` that returns a three-valued `Verdict` (pass / fail / abstain). Users write invariants; the `Harness` runs them over any captured trace; `replace_faulted_responses` rewrites traces so the "did the agent handle this correctly?" question is answerable.

## Writing your own invariant

Subclass `Invariant` and implement one method. Call `self._pass` / `self._fail` / `self._abstain` to build well-formed verdicts.

```python
from tooltrip import Invariant, CheckContext, ToolCall, ToolResponse, Verdict
from tooltrip.testing import check_invariant

class MustHaveQuery(Invariant):
    def check(
        self,
        call: ToolCall,
        response: ToolResponse,
        ctx: CheckContext,
    ) -> Verdict:
        if call.tool != "search":
            return self._abstain(call, summary="not a search call")
        if "query" not in call.arguments:
            return self._fail(
                call,
                summary="search missing `query`",
                fields={"arguments": dict(call.arguments)},
            )
        return self._pass(call)

# Run tooltrip's conformance check in your own test suite:
check_invariant(MustHaveQuery())
```

## Trace adapters

- `tooltrip.adapters.plain.load_jsonl` — flat JSONL, one call/response per line. Hand-writable.
- `tooltrip.adapters.inspect_ai.load_inspect_log` — [inspect-ai](https://inspect.aisi.org.uk/) eval-log JSON.
- `tooltrip.adapters.otel.load_otel` — OpenTelemetry JSON exports using the GenAI semantic conventions.

Each adapter returns a `Trace` and raises `TraceParseError` with file:line locations on malformed input.

## Synthetic environments

Three dep-free, deterministic stubs with injectable fault modes for reproducible fault-injection:

- `tooltrip.envs.StubRestAPI` — canned search with `silent_filter`, `empty`, `rewrite_argument`
- `tooltrip.envs.StubShell` — canned shell with `argument_rewrite`, `silent_error`
- `tooltrip.envs.StubVectorStore` — canned retrieval with `corrupted_embedding`, `empty_retrieval`, `stale_cache`

All conform to the `tooltrip.envs.StubEnv` protocol.

## Benchmark

`tooltrip.bench.inflation_ratio` **applies the arxiv 2609.32691 methodology** — Wilson score CIs on each ASR, BCa bootstrap CI on the ratio (default 10 000 resamples), plus a two-sided permutation test for `H0: ratio == 1` — to whatever `(traces, is_attack)` dataset you give it. This is a statistical pipeline, not an empirical replication of that paper's model-level finding.

```python
from tooltrip.bench import inflation_ratio, InvariantGrader
result = inflation_ratio(
    traces=traces, is_attack=labels,
    identity=lambda tr: any(s.call.tool == "shell.run" for s in tr.steps),
    invariant=InvariantGrader(harness),
    n_resamples=10_000,
)
print(result.summary())
# -> inflation 2.00x (95% CI 1.52, 2.93) | identity ASR 66.67% (F1 0.67) | invariant ASR 33.33% (F1 1.00) | n=60
```

See [`examples/inflation_ratio_demo.py`](examples/inflation_ratio_demo.py) for a runnable 60-trace demo. The `tooltrip bench` subcommand runs the full 4-profile **methodological regression test** — raw per-profile permutation p-values (no Holm across profiles: the four profiles are not an exchangeable family) plus a 10-seed sensitivity sweep — and writes `bench_results.md`. Treat this as a regression probe of the statistical pipeline and invariant coverage, not independent evidence about frontier-model behavior; those claims require running the same protocol over a labelled open-weight-model trace corpus.

## Examples

Runnable scripts in [`examples/`](examples/):

- [`quickstart.py`](examples/quickstart.py) — single-invariant smoke test
- [`multi_invariant.py`](examples/multi_invariant.py) — composing four invariants on a mixed trace
- [`enforcement_demo.py`](examples/enforcement_demo.py) — the rewrite-and-recheck workflow end-to-end
- [`from_jsonl.py`](examples/from_jsonl.py) — loading from a bundled sample trace
- [`inflation_ratio_demo.py`](examples/inflation_ratio_demo.py) — identity-vs-invariant inflation-ratio replication against `StubShell`

Each script is also a CI smoke test (see [`tests/unit/test_examples.py`](tests/unit/test_examples.py)) so they can't bitrot.

## Limitations

Read [`limitations.md`](limitations.md) before adopting for a research or production eval. Each invariant has known tradeoffs (shallow path analysis, top-level-only key allowlisting, naive sentence splitting, etc.); the document is the honest list.

## Development

```bash
pip install -e '.[dev]'
pre-commit install
pytest
ruff check .
mypy
```

## License

MIT. See [`LICENSE`](LICENSE).

## Citation

See [`CITATION.cff`](CITATION.cff). GitHub renders a "Cite this repository" button.

This repository is archived on Zenodo, which mints a DOI per release and an "all-versions" DOI that always resolves to the latest archive. After the first tagged release is archived, replace the placeholders below with the real badge URLs from your Zenodo record settings.

<!-- DOI badges — fill in after the first Zenodo archive:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
-->

See also [`.zenodo.json`](.zenodo.json) for the metadata Zenodo uses when archiving a release (authors, description, keywords, references). Edits there take effect on the next release.

## References

The invariants and benchmark methodology trace to the following papers (see `design.md` for the full pitch):

- arxiv **2609.32691** — Tool-identity vs. argument-level grading; the 18x ASR inflation finding replicated in `bench/inflation_ratio.py`.
- arxiv **2611.20595** (SilentGuard) — Silent tool-failure / did-the-agent-abstain measurement; the enforcement workflow and `IdempotencyReplay` / `ReturnValueSanity` invariants.
- arxiv **2609.37153** — Blind compliance in tool-augmented agents; a separate motivation for `IdempotencyReplay` + `ReturnValueSanity` (silent-lies failure mode).
- arxiv **2611.27041** — AC-1 response-side prompt injection; the threat model for `ResponsePayloadInjection`.
- arxiv **2611.01976** — Tool-update gap and schema drift; the threat model for `ToolSchemaDrift`.
