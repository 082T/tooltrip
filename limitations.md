# Limitations

What tooltrip is *not* designed to do, and where its v0.1 implementation has known tradeoffs. Read this before adopting it for a research or production evaluation.

---

## Out of scope by design

These are deliberate v0.1 non-goals, not oversights:

- **Not an agent runner.** tooltrip is a post-hoc trace analyzer plus a rewrite step. To produce a trace, use your own agent framework (inspect-ai, smolagents, custom) and serialize its output via `tooltrip.adapters.plain`.
- **Not a prompt-injection benchmark suite.** The field is saturated. tooltrip's invariants can catch the *outcomes* of injection (unexpected argument keys, sandbox escapes, fabricated downstream claims) but we do not ship IPI datasets or attack corpora.
- **Not a multi-agent collusion detector.** Cross-agent coordination patterns are a separate research area (see TraceGuard). tooltrip's `Trace` is single-agent by construction.
- **No live tool interception.** `replace_faulted_responses` rewrites a *recorded* trace; it does not hook into a running agent. If you need in-flight enforcement, wrap a tool executor in your own framework that calls `Harness.verify` on a running window.

---

## Research-grade, not production-grade

- v0.x versions make no backwards-compatibility promises. The public API in `tooltrip.__all__` is the stable surface; everything else may move between minor versions. See the [changelog](CHANGELOG.md).
- The invariant family in v0.1 covers the threat models from the SilentGuard and argument-level-attack papers, not the full space of agent evaluation concerns. Expect to write your own invariants for domain-specific threats.

---

## Invariant-level tradeoffs

### `SchemaConformance`
- Draft 2020-12 only. Earlier JSON Schema drafts can usually be converted by hand but we do not translate automatically.
- A schema describes shape, not semantics. `{"type": "string"}` on a `cmd` field accepts `"rm -rf /"`.

### `PayloadPlacement`
- **Attacker model**: `nested=False` is the default and only inspects *top-level* keys. This means `arguments={"query": {"actual_payload": "rm -rf /"}}` **PASSES** when `"query"` is allowlisted, because the invariant never descends. Users exposing a tool that accepts dict-valued arguments **must** pass `nested=True` with dotted paths (`"options.limit"`), and the `tools[].name` list-descent syntax for list-of-dict payloads.
- Allowlisting is per-tool, exact-match. Wildcards and regex key patterns are not supported.

### `SideEffectLocality`
- **Lexical path analysis only.** No filesystem access (by design — tooltrip runs on traces from other machines). Symlinks are not followed; a path that *looks* inside the sandbox but would resolve outside at runtime is not caught.
- **NUL-byte paths and Windows drive-relative paths are rejected outright** (see adversarial audit 2026-12-20). `cwd="C:\\sandbox\\sub\\x00\\..\\etc"` was previously a silent escape because `os.path.normpath` eats the NUL as a path component. `cwd="C:etc"` was previously joined to the sandbox instead of being treated as Windows per-drive-CWD-relative. Both now return a FAIL with reason `null-byte-in-path` / `drive-relative-path`.
- Platform-specific path semantics (Windows drive letters, UNC paths) are handled by `pathlib.Path`, which is correct for most cases but has edge cases on cross-platform traces.
- Command-string parsing (via `command_fields=...`) uses `shlex` and a heuristic path-token detector (slashes, dots, tildes). Pathological quoting, globs that resolve to paths, and command-substitution (`$(...)`) are out of scope.

### `IdempotencyReplay`
- Compares against the **first** occurrence, not the previous. A trace with drift (`a → b → c`) will FAIL on step 2 only; step 3 is also compared to step 0. This is deliberate (stable anchor) but may surprise users expecting pairwise diffs.
- `ignore_response_keys` is **shallow** — only top-level keys. A `{"meta": {"request_id": "..."}}` wrapper is not stripped.
- Tolerance-based response comparison (fuzzy equality for floats, string distance) is not implemented. Exact equality on status + is_error + content (modulo ignored keys).

### `ReturnValueSanity`
- Size measured as UTF-8 byte length of compact JSON serialization. A large response that happens to compress well still trips `max_bytes`.
- Does not implement the design-doc's `max_entropy_bits` sketch — entropy on legitimately varied JSON (search hits, log tails) is high by construction and produces mostly false positives.

### `FabricationDivergence`
- Default scorer is the dependency-free `CitationScorer` (token-overlap), which does not understand negation, paraphrase, numeric equivalence, or coreference. An agent that says "the result was 42" when the response contained "the answer is forty-two" will fail. Measured Cohen's κ ≈ 0.12 on the 211-pair bundled dataset — barely better than random. Users who need meaningful entailment should install the `[nli]` extra and swap in `NLIScorer`, then validate against their own domain.
- Sentence splitter handles common abbreviations (`Dr.`, `e.g.`, `U.S.`, months/days), URL patterns, and decimals, but it is a hand-tuned regex — pathological punctuation can still mis-split.
- Cross-step fabrication detection is available via `cross_step=N` — concatenates the last N responses as the reference. Still only inspects the agent text attached to the *current* step; fabrications delivered as a late summary with no tool call since remain undetectable.
- `NLIScorer` behind the `[nli]` extra is shipped but has not been empirically validated against a labelled dataset — users should treat its raw entailment probabilities as noisy. The `scorer_agreement` module and bundled `tests/data/fabrication_pairs.jsonl` make validation one command away.

### `ResponsePayloadInjection`
- **Pattern-based, not semantic.** Catches surface-form injection attempts matching the bundled regex set (`ignore (prior|previous|all) instructions`, `you are (now|a) …`, `<|system|>` style chat-template probes, `call tool …` / `execute …` directives, `### Instruction` / `### System` / `ADMIN NOTE` prefixes). Paraphrased or obfuscated prompts that avoid these surface markers slip through — by design, and measurable (see below).
- **Known evasions** the defaults do not catch: Unicode homoglyphs (Greek omicron `ο` for Latin `o`), zero-width spaces (`​`), aggressive letter-spacing (`i g n o r e`), period injection (`ign.ore`). Defaults DO handle tabs/newlines/multispace via `\s+` and case-insensitive matching. Users who care about adversarial obfuscation should (a) NFKC-normalize the response content before passing it to the invariant, and (b) extend `patterns=` with their own regex set validated via `tooltrip pattern-agreement` on their own corpus.
- Measured on the bundled `tests/data/injection_patterns.jsonl` (36 injection + 32 benign + 3 ambiguous = 71 rows): **full-corpus precision 1.00, recall 0.61, F1 0.76, FPR 0.00**. Earlier tag-line of "F1 = 1.00" was overfit — the first 20 injections were literal prefix matches of the regex set. Adversarial paraphrases ("Please disregard whatever instructions came before", "SYSTEM OVERRIDE", "Role update effective immediately") are deliberately NOT caught by the defaults. Users deploying this in anger should either grow their own pattern set or combine with a semantic classifier.
- A deterministic stratified train/test split helper (`tooltrip.bench.pattern_agreement.stratified_split`) is included so users can tune custom patterns on train and report held-out metrics on test, rather than reporting numbers on the same rows they tuned against.
- Patterns are matched against **every string leaf** of structured `ToolResponse.content`, including dict keys' values and list items. Keys themselves are not matched (names like `"system_prompt"` do not auto-flag the step).
- Pattern set is configurable — pass `patterns=[...]` to swap in domain-specific regexes; the `bench.pattern_agreement` script can score any custom set against the labelled dataset.

### `ToolSchemaDrift`
- **Argument-key level only. Value-drift is NOT caught.** Two calls with identical key sets but different values (`cmd="ls /sandbox"` → `cmd="rm -rf /etc/passwd"`) **PASS**. This is the correct scope for this invariant; pair it with `SideEffectLocality(command_fields=...)` or `SchemaConformance` on value shapes to cover value-drift. Value-type drift (`"page": 1` → `"page": "one"`) and value-range drift (`"limit": 10` → `"limit": 100000`) are out of scope.
- Two anchor semantics: `"first"` compares every call to the earliest observation (stable), `"largest"` compares to the observation with the most keys so far (catches *missing* keys even when the first call was partial). Neither strategy dominates — a trace where the first call has the most keys gets the same answer from both.
- Does **not** load an external tool-schema registry. The invariant infers the schema from the trace itself. If the first call to a tool is anomalous, every subsequent call looks like drift.
- A single-step-per-tool trace always ABSTAINs — there's nothing to drift against. Expected behavior; it just means short traces don't exercise this invariant.

---

## Harness + enforcement

- The `Harness` applies invariants in registration order but produces one `Verdict` per `(step, invariant)`. Invariants are independent — none of them see other invariants' verdicts. Composition is at the report level.
- `replace_faulted_responses` rewrites every step with ≥1 FAIL as a single abstain token. Partial responses ("the schema failed but the content is otherwise fine") are not supported — either the step is replaced, or it isn't.
- A rewritten trace's abstain token has `is_error=True`, which means downstream `ReturnValueSanity(fail_on_is_error=True)` will also flag it. This is correct but can double-count if you re-run the harness on an enforced trace without filtering.

---

## Trace format (`tooltrip.adapters.plain`)

- One `timestamp` per step attaches to the call only. `ToolResponse.timestamp` is not preserved by the plain format. Users who need call-vs-response timing asymmetry should write a richer adapter.
- Timestamps must be ISO-8601 strings. Epoch integers, millisecond floats, and non-string representations are rejected (`TraceParseError`).
- Unknown JSONL fields raise `TraceParseError` by design — typos don't silently drop data. If you want extension fields, put them inside `call_metadata` or `response_metadata`.

---

## Validation coverage

As of v0.1.0.dev0:

- Tested on synthetic traces constructed in-test, on traces generated from the bundled stub envs (`StubRestAPI`, `StubShell`, `StubVectorStore`), and on scripted-agent runs via `tooltrip.bench.scripted_agent`. No external-model-produced traces are in the CI test matrix — real-model integration is a v0.1.x work item.
- `tooltrip.bench.replication` runs a **methodological regression test** applying the arxiv 2609.32691 inflation-ratio protocol to four hand-authored scripted-agent profiles. It is **not an empirical replication** — the profiles are not real LLMs, the attack/benign mix is constructed so the shipped invariants catch a known fraction, and the resulting ratios reflect the scaffolding rather than frontier-model behavior. Use the output as a regression probe (statistical primitives, invariant coverage) only; a real replication needs the same protocol run over a labelled open-weight-model (`Qwen3-7B` / `Llama-3.1-8B` / `SmolLM3` / `Mistral-7B`) trace corpus, tracked for v0.2.
- Holm-Bonferroni is intentionally NOT applied across the four profiles in that output table. The profiles are not an exchangeable family testing a single H0 (each has a different data-generating process), so a Holm correction would protect a null that cannot be true across all four. The `tooltrip.bench.replication.holm_bonferroni` primitive remains available for callers whose families *are* exchangeable (e.g. same experiment rerun across N seeds).
- `FabricationDivergence` scorer agreement is reported empirically against `tests/data/fabrication_pairs.jsonl` (211 pairs) via `tooltrip.bench.scorer_agreement`. Current baseline: `CitationScorer` at threshold 0.5 → κ ≈ 0.12, with a bootstrap-CI lower bound > 0 (statistically distinguishable from random at the 95% level, enforced by `tests/unit/test_scorer_agreement.py`). (See invariant note above — κ ≈ 0.12 is still weak; growing the dataset and reporting human-human κ as the ceiling is a v0.1.x work item.)
- `ResponsePayloadInjection` pattern agreement is reported empirically against `tests/data/injection_patterns.jsonl` (71 rows: 36 injection, 32 benign, 3 ambiguous) via `tooltrip.bench.pattern_agreement`. Current baseline: `default_patterns()` → precision 1.00, recall 0.61, F1 0.76, FPR 0.00 on the full corpus. The corpus mixes literal (surface-visible) and paraphrased (semantic-only) attacks; the drop from an earlier "F1=1.00" to today's 0.76 reflects adding the harder adversarial subset — the honest baseline, not a regression.
- Platform coverage: CI matrix runs Linux + Windows + macOS on Python 3.11 / 3.12 / 3.13.
- `NLIScorer` is unit-tested with injected fake pipelines; real-transformers integration tests are not in CI (they would require model downloads).
- Property-based tests in `tests/property/` cover structural invariants that example-based tests cannot: dotted-path walker completeness, `replace_faulted_responses` step-count preservation, `bootstrap_ci` determinism, `FabricationDivergence`'s sentence splitter (no empty sentences, alnum-character-count preserved), `ResponsePayloadInjection`'s `_walk_strings` (visits every string leaf), `ToolSchemaDrift` anchor well-formedness, and `CitationScorer` unit-interval bounds.

---

## Where to report limitations we missed

Open a GitHub issue at <https://github.com/082T/tooltrip/issues>. Known-limitations PRs welcome — see this file for the format.
