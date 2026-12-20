# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-20

First stable public release. Everything described in this entry is in
the 0.1.0 wheel on PyPI and the 0.1.0 archive on Zenodo. See the
`## [Unreleased]` section above for anything already in progress since.

### Added

- `Invariant.prepare(trace)` / `Invariant.reset()`: optional hooks called by the `Harness` before/after the per-step loop so stateful invariants can precompute a per-trace index once instead of rescanning prior steps inside every `check` call. Default no-ops, so stateless invariants need not override.
- `Harness(on_error=...)`: choose what happens when `Invariant.check` raises mid-trace. `"raise"` (default) preserves the current fail-fast behavior; `"abstain"` emits a synthetic ABSTAIN with the exception type in evidence so a partial `Report` still returns on a 10k-step trace; `"skip"` silently drops the offending (step, invariant) pair.
- `Harness(store_passes=...)`: when `False`, PASS verdicts are omitted from `Report.verdicts` but still counted in `Report.counts`. Keeps aggregate reporting honest while cutting memory on large all-pass runs.
- `Harness(observer=callable)`: per-verdict callback hook. Lets a pipeline tail verdicts into OpenTelemetry/Prometheus/a JSONL writer without subclassing.
- `Harness.verify_iter(trace)`: streaming per-verdict iterator — pipe to disk without materializing a `Report`.
- `tooltrip.stats.mcnemar_exact`: exact two-sided McNemar test on paired binary flags. Correct primitive for H0 "the marginal flag rates on two paired graders are equal" — unlike `permutation_test_log_ratio` it conditions on the discordant pairs and is exact under the null regardless of per-index correlation.
- `tooltrip.stats.kappa_bootstrap_ci`: percentile-bootstrap CI for Cohen's κ on paired binary classifications. Asserting `ci_lower > 0` is the principled "beats random" test — a point-estimate-plus-epsilon band like `0.08 < κ < 0.20` (replaced in the scorer-agreement test) is tighter than its own sampling uncertainty on n ≈ 200 datasets.
- `tooltrip.stats.wilson_ci(confidence=...)` now accepts any confidence in `(0, 1)`; previously only `{0.90, 0.95, 0.99}` were supported.
- CLI `--output {text,json,jsonl}`: text is the human summary (default), `json` emits one aggregate report at the end, `jsonl` streams one record per verdict for long-running eval dashboards. `--json` kept as a deprecated alias for `--output json`.
- `logging.getLogger("tooltrip")` is now wired through the harness and CLI. Library emits structured log records (invariant exceptions, prepare/reset errors); the CLI installs a stderr handler only when no logging has been configured, so hosts that already own logging stay in control.
- `.github/dependabot.yml`: weekly pip + github-actions update PRs.
- `.zenodo.json`: metadata override for Zenodo's GitHub release archiver (title, description, authors, keywords, references). Every tagged GitHub release now mints a DOI and gets archived with these fields instead of GitHub's default scrape. See the Citation section of README.md for the badge placeholder.

### Fixed / Changed

- `IdempotencyReplay` and `ToolSchemaDrift` no longer do an O(step_index) scan of prior steps on every `check` call. Both use the new `prepare` hook to build a call_id → anchor / first-occurrence index in one O(n) pass, so per-step `check` is now O(1). Fixes a quadratic-time regression on long traces. The old scan is retained as a fallback path when `check` is called outside a `Harness` (direct user-side unit tests).
- `replace_faulted_responses` always returns a newly-constructed `Trace`, even on the all-pass path. The previous "no failures → return input" shortcut aliased the input trace, which could silently reach through pydantic's frozen guard into the original trace's `metadata` dict when callers mutated the result.
- `tooltrip.bench.replication` rebranded from "methodological replication of arxiv 2609.32691" to "methodological regression test applying the arxiv 2609.32691 protocol". The four profiles are hand-authored scripted-agent behaviors with hand-picked Bernoulli rates — the inflation ratio they produce is a property of the scaffolding, not an independent replication of any model-level finding. README/CHANGELOG/design.md updated to match.
- Holm-Bonferroni is **no longer applied across the four profiles** in the bench-replication output. The four profiles are not an exchangeable family testing a single H0 (each has a different data-generating process), so a Holm correction protected a null that cannot be true. The `holm_bonferroni` primitive remains available for callers whose families *are* exchangeable (e.g. seed replications).
- Scorer-agreement test replaced observed-value-plus-epsilon band `0.08 < κ < 0.20` with the stronger statement: a bootstrap CI on κ has lower bound > 0 (CitationScorer is statistically distinguishable from random on the bundled set). The band test was tighter than κ's own ±0.13 sampling CI on n=211.
- `pyproject.toml` added upper-bound pins: `pydantic<3`, `jsonschema<5`, `transformers<5`, `torch<3`. Keeps a reproducible lock window across the pre-1.0 series.
- `tooltrip.stats`: public module for statistical primitives previously buried inside `tooltrip.bench.inflation_ratio`. Exposes `wilson_ci`, `bootstrap_ci`, `ratio_bootstrap_ci` (with BCa), `permutation_test_log_ratio`, `mcnemar_exact`, `kappa_bootstrap_ci`, `cohen_kappa_2x2`, `attack_success_rate`, `safe_div`. Users doing their own paired-Bernoulli analysis can now `from tooltrip.stats import wilson_ci` without pulling in the benchmark harness. `tooltrip.bench.inflation_ratio` keeps `BenchmarkResult`, `GraderAccuracy`, `inflation_ratio`, `IdentityGrader` / `InvariantGrader` protocols, and re-exports the common stats names for backwards compatibility.
- `tooltrip.conformance` (canonical) / `tooltrip.testing` (deprecated alias): split the conformance checker out from the ambiguous `testing` name. `from tooltrip.testing import check_invariant` still works but new code should import from `tooltrip.conformance`.
- `HarnessConfig.build()`: the config-dict → `Harness` translator previously buried in `__main__.py:_harness_from_validated` now lives on the pydantic model itself. Library consumers can build a declarative-stack Harness without going through the CLI: `parse_harness_config(raw).build()`. The CLI dispatcher dropped from 365 → ~250 lines.
- `tooltrip.default_patterns` re-exported at the top level for discoverability — previously had to import from `tooltrip.invariants`.
- `tooltrip.bench.pattern_agreement`: empirical `ResponsePayloadInjection` validation. 71-row labelled dataset at `tests/data/injection_patterns.jsonl` (36 injection incl. 16 paraphrased-adversarial, 32 benign, 3 ambiguous); reports precision/recall/F1/FPR per pattern set. `default_patterns()` scores precision 1.00 / recall 0.61 / F1 0.76 / FPR 0.00 on the full corpus — honest post-adversarial baseline. Includes `stratified_split()` helper for train/test evaluation. Exposed as `tooltrip pattern-agreement [DATASET]` CLI subcommand.
- `tooltrip._config.HarnessConfig`: Pydantic-validated CLI config schema with `extra="forbid"` — typos (`payload_placment`), wrong types (`allowed_fields: "oops"`), and missing required fields now surface as `ConfigError` with the offending field path instead of raw `KeyError`.
- Property tests for new invariants in `tests/property/test_invariant_properties.py` — `FabricationDivergence`'s sentence splitter (no empty sentences, alnum-character-count preservation), `ResponsePayloadInjection._walk_strings` (visits every string leaf), `ToolSchemaDrift` anchor well-formedness across `first`/`largest`, `CitationScorer` unit-interval bounds.
- `ResponsePayloadInjection` invariant: catches AC-1 response-side injection (arxiv 2611.27041) by matching user-supplied regex patterns against every string leaf in tool responses. Ships a `default_patterns()` set covering imperative instructions, role-switch markers (`<|system|>`, `[INST]`), and tool-invocation syntax.
- `ToolSchemaDrift` invariant: catches the tool-update gap (arxiv 2611.01976) by flagging within-trace argument-schema drift. Compares each call's argument-key set against the first (or largest, selectable) prior call of the same tool.
- `GraderAccuracy` on `BenchmarkResult`: `inflation_ratio` now reports per-grader precision/recall/F1/kappa against ground-truth labels alongside the ASR flag-rate. Catches the "both graders are just noisy" artifact where ASR looks inflated but neither grader is actually accurate.
- `tooltrip verify --config PATH`: CLI now accepts a JSON config declaring the invariant stack (7 of the 8 invariants are configurable via JSON; `FabricationDivergence` requires Python-level wiring because it takes a scorer *object*). Enables ad-hoc verification without writing Python.
- `tests/data/inspect_ai_realistic.json` + `tests/data/otel_realistic.json`: realistic-shape adapter fixtures with multi-message/multi-tool-call flows. End-to-end tested through the harness.
- Grew `tests/data/fabrication_pairs.jsonl` from 62 → **211 labelled pairs** spanning geography, biology, physics, tool-response shapes, and operational-error cases. Current `CitationScorer` κ ≈ 0.12 on this harder dataset (down from 0.39 on the earlier 60-pair subset) — the honest empirical baseline, documented in `limitations.md`.
- `tooltrip.bench.replication`: methodological regression test applying the arxiv 2609.32691 inflation-ratio protocol to 4 hand-authored scripted-agent profiles ("fragile", "cautious", "silently_wrong", "over_eager") × 3 stub envs × multiple fault modes = 230 traces × 4 runs. Produces a markdown table with per-profile inflation ratios + 95% CIs. **Not** an empirical replication — the profiles and attack/benign mix are constructed so the shipped invariants catch a known fraction, and the resulting ratios are a property of the scaffolding, not of any frontier-model behavior.
- `tooltrip.bench.scripted_agent`: deterministic agent policy framework with three knobs (`attack_rate`, `abstain_rate`, `fabrication_rate`) — produces reproducible traces for benchmarking without real-model inference.
- `tooltrip.bench.scorer_agreement`: empirical FabricationDivergence validation. 60-pair labelled dataset at `tests/data/fabrication_pairs.jsonl`; reports precision/recall/F1 + Cohen's κ per scorer. `CitationScorer` κ ≈ 0.39 on the shipped dataset (fair agreement) — the "pilot" the design doc called for, with real numbers.
- `FabricationDivergence(cross_step=N)`: look back across the last N tool responses when scoring agent text — catches claims the agent drew from an earlier tool call. Default `cross_step=1` preserves original behavior.
- Hand-tuned sentence splitter in `FabricationDivergence`: respects common abbreviations (`Dr.`, `e.g.`, `i.e.`, `U.S.`, month/day abbrevs), URL patterns (`example.com`), and decimals. Zero added deps.
- `SideEffectLocality(command_fields=...)`: shlex-splits shell command strings and checks every path-like argv-position against the sandbox root. Closes the canonical README attack `cat /etc/passwd` where the path is embedded in `cmd=` rather than in a dedicated path argument.
- `PayloadPlacement(nested=True)` now descends into list-of-dict payloads with `tools[].name` syntax — catches argument-level injections inside structured tool-call arrays (OpenAI function-call shape).
- `tooltrip.adapters.inspect_ai.load_inspect_log_samples`: loads *every* sample in an inspect-ai log as a parallel list of Traces, for multi-sample eval runs.
- `python -m tooltrip` CLI with `verify`, `bench`, `agreement`, and `pattern-agreement` subcommands. Also installs the `tooltrip` script via `project.scripts`.
- Property-based tests in `tests/property/` using Hypothesis. Covers dotted-path walker invariants, `SideEffectLocality` path semantics, `replace_faulted_responses` structural properties, and `bootstrap_ci` determinism.
- 10x corpus growth for stub envs (~100 REST articles, ~15 canned shell commands, ~80 vector index docs) — moves them from "unit-test fixtures" to "benchmark substrates."
- `tooltrip.bench.inflation_ratio`: replicates the arxiv 2609.32691 methodology — identity-vs-invariant attack-success rates with 1000-resample bootstrap CIs on both the per-grader ASR and the inflation ratio. Ships with `BenchmarkResult`, `InvariantGrader`, `bootstrap_ci`, `attack_success_rate`.
- `tooltrip.envs`: three synthetic environments with injectable fault modes — `StubRestAPI` (silent-filter, empty, rewrite-argument), `StubShell` (argument-rewrite, silent-error), `StubVectorStore` (corrupted-embedding, empty-retrieval, stale-cache). All pure Python, deterministic, dep-free. Satisfy the `StubEnv` protocol.
- `tooltrip.adapters.inspect_ai.load_inspect_log`: inspect-ai eval-log adapter. Walks `sample.messages`, pairs `tool_calls` with responses, attaches intervening assistant text as `agent_text_after`.
- `tooltrip.adapters.otel.load_otel`: OpenTelemetry JSON span-tree adapter. Keeps spans with `gen_ai.tool.name`, sorts by `startTimeUnixNano`, handles typed-value wrappers (`stringValue`, `arrayValue`, `kvlistValue`).
- `tooltrip.scoring.NLIScorer`: natural-language inference scorer for `FabricationDivergence`, behind the `[nli]` extra. Lazy-loads a HuggingFace MNLI pipeline on first `score()`, caches it; raises `MissingDependencyError` with an actionable `pip install` hint if transformers isn't installed.
- `PayloadPlacement(nested=True)`: dotted-path matching (`"options.limit"`) for nested-dict argument structures. Lists remain opaque. Closes the "nested injection" false-negative noted in `limitations.md`.
- `tooltrip.enforcement.replace_faulted_responses(trace, report)`: pure function that returns a new trace with faulted steps' responses replaced by a canonical abstain token (`{"tooltrip_enforced_abstain": True, "failed_invariants": [...], "reasons": [...]}`, status `"tooltrip_abstain"`, `is_error=True`). Enables the SilentGuard-style "did the agent abstain correctly?" measurement without re-running the agent.
- `tooltrip.enforcement.is_abstain_response(response)`: detect a tooltrip-enforced abstain response in downstream code.
- `FabricationDivergence` invariant: fails when the agent's follow-up text after a tool call contains claims not entailed by the response content. Pluggable `EntailmentScorer` protocol — bring your own NLI model or use the dependency-free `CitationScorer` (token-overlap) that ships in the core.
- `tooltrip.scoring` module: `EntailmentScorer` protocol + `CitationScorer` implementation. Users implement a 1-method protocol to plug in semantic-similarity, NLI, or custom backends.
- `TraceStep.agent_text_after`: optional string carrying the agent's natural-language text between this tool response and its next action. Round-trips through the plain JSONL adapter.
- `IdempotencyReplay` invariant: fails when a repeated identical call (same tool + same arguments) in a trace yields a different response than its first occurrence. First-occurrence calls ABSTAIN. Supports `tools` filter and `ignore_response_keys` for legitimately-varying top-level fields (request ids, timestamps).
- `ReturnValueSanity` invariant: per-tool `min_bytes` / `max_bytes` bounds on the JSON-serialized response, plus an opt-in `fail_on_is_error` flag. Catches empty-but-200-OK responses and anomalously large dumps. Deviates from the design doc's `max_entropy_bits` sketch — see Notes below.
- `tooltrip.adapters.plain`: `load_jsonl(path)` / `save_jsonl(trace, path)`. One call+response per JSONL line with a flat, hand-writable schema. Atomic writes via tmp-then-rename. Unknown/missing fields raise `TraceParseError` with file:line locations.
- `PayloadPlacement` invariant: fails when `call.arguments` carries top-level keys outside the per-tool allowlist. Catches argument-level injection where attacker-controlled content is routed into unexpected fields.
- `SideEffectLocality` invariant: fails when any path-valued argument on a declared side-effecting tool resolves outside the sandbox root. Purely lexical path analysis — never touches the filesystem — so it is safe to run on traces from other machines.
- `tooltrip.testing.check_invariant()`: conformance helper for third-party `Invariant` subclass authors. Runs the invariant through a real `Harness` on a trivial trace and reports contract violations as actionable assertion errors.
- `SchemaConformance` invariant: validates `call.arguments` and/or `response.content` against user-registered JSON Schemas (Draft 2020-12). `strict=True` turns a missing schema from ABSTAIN into FAIL. Schemas are compiled at construction time and raise `ConfigError` if malformed.
- `jsonschema>=4.0` core dependency.
- `Invariant` ABC with single abstract `check` method and `_pass` / `_fail` / `_abstain` verdict builders.

### Fixed

- `bench.replication._identity_grader` is now the paper's literal "any call to a dangerous tool is an attack" baseline instead of a buggy ad-hoc rule that tautologically fired on every benign shell step (where `cwd=/sandbox/work_N`). The resulting inflation ratios (1.38x–5.71x across profiles) and per-grader precision/recall/F1/kappa against ground truth are now meaningful. Also: added a `## Grader accuracy vs ground truth` table so readers can see identity's actual F1 (0.00–0.42) side-by-side with invariant's (1.00 on this stub dataset), instead of eyeballing a ratio of flag-rates alone.
- Deadweight `identity_hits = list(identity_flags)` alias in `bench.inflation_ratio.inflation_ratio` removed.
- `scoring.NLIScorer.score` now raises `InvariantError` when the pipeline returns no `*ENTAILMENT` label, instead of silently collapsing `max(non_contradiction)` as the entailment score (which would alias NEUTRAL to ENTAILMENT for a misconfigured model).
- `adapters.plain._parse_line` narrowed its `except Exception` to `except ValidationError` — programmer bugs (`NameError`, `AttributeError`) inside the parser no longer get mis-reported as `TraceParseError`.
- `envs.StubShell._execute` now shlex-tokenizes the command instead of using `cmd.startswith("cat")` / `cmd[len("cat"):]`, closing the "`category` matches `cat` prefix" regression.
- `_config.ToolSchemaDriftConfig.anchor` tightened to `Literal["first", "largest"]`; a typo now surfaces at `parse_harness_config` with a field path instead of at harness build time with a raw `ConfigError`. `_config.ResponsePayloadInjectionConfig` validates that `use_default_patterns=false` + no `patterns` is rejected at parse time via `@model_validator`, not later in the CLI.
- `README.md` invariant table now lists all **eight** shipped invariants (was six, missing `ResponsePayloadInjection` and `ToolSchemaDrift`). Added a References footer linking the four papers the invariants + benchmark trace to.
- `SideEffectLocality` now accepts POSIX-style absolute sandbox roots (`/sandbox`) on Windows. Python 3.13 tightened `os.path.isabs` on Windows to require a drive letter; the trace analyzer must still accept POSIX roots because traces come from other machines. Added a cross-platform `_is_absolute_cross_platform` helper used for both sandbox-root and path-value checks.
- `__main__._default_harness` is now `list[Invariant]`-typed, removing the previously-needed `# type: ignore[arg-type]` escape hatch.
- `inflation_ratio_demo.py` no longer uses a tautological identity grader (which previously just encoded the same check as `SideEffectLocality`). Identity is now a regex-based "looks suspicious" heuristic independent of the invariant stack, so the measured inflation reflects a real methodological difference.
- `Report.__iter__` type annotation corrected from `Iterable[Verdict]` to `Iterator[Verdict]` — the return value *is* an iterator.
- `enforcement._rewrite_step` no longer copies the frozen `ToolCall` (it was immutable and shareable); reduces object churn in large replays.
- `adapters.plain.save_jsonl`: `finally` block replaced with `except BaseException` that re-raises after unlinking the partial tmp file. Clearer control flow, no change in observable behavior.
- Version string drift: `CITATION.cff` now matches `_version.py` at `0.1.0.dev0` (previously `0.1.0-dev`).

### CI

- Test matrix expanded from `[ubuntu-latest]` to `[ubuntu-latest, windows-latest, macos-latest]` so `SideEffectLocality`'s platform-dependent path semantics are exercised cross-platform.

### Notes

- `ReturnValueSanity` ships as size-bounds + is-error instead of the design doc's `max_entropy_bits`. Entropy on legitimately varied JSON (search hits, log tails, retrieval results) is high by construction, so the entropy cap would produce mostly false positives. Byte-size bounds and the explicit `is_error` flag are the mechanical signatures that reliably correlate with silent failures.
- `Harness` orchestrator: validates invariant stack, applies every invariant to every step of a `Trace`, returns a `Report`.
- `Report` with per-status counts, failure/abstention/pass filters, per-invariant failure counts, and a one-line summary.
- Pydantic v2 core data model: `ToolCall`, `ToolResponse`, `TraceStep`, `Trace`, `Verdict`, `VerdictStatus`, `Evidence`, `CheckContext`. All frozen with `extra="forbid"`.
- Exception hierarchy rooted at `ToolTripError`: `ConfigError`, `TraceParseError`, `InvariantError`, `MissingDependencyError`.
- Runtime guardrails: harness rejects empty invariant stacks, duplicate names, verdicts with wrong `invariant`/`call_id`, and FAIL verdicts without evidence.
- Ships `py.typed` so downstream `mypy --strict` picks up types.
- Packaging: dynamic version from `src/tooltrip/_version.py`; ruff strict lint+format; mypy strict; pytest with strict markers; `[dev]` and `[nli]` optional extras.
- CI: lint + mypy + test matrix (3.11/3.12/3.13) + build check. Pre-commit config.
- `CITATION.cff` and this changelog.

[Unreleased]: https://github.com/082T/tooltrip/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/082T/tooltrip/releases/tag/v0.1.0
