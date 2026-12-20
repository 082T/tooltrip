# tooltrip

**One-line pitch:** A Python library of declarative, machine-checkable invariants over tool-call arguments and responses that catch silent failures, argument-level attacks, and fabrication divergence in LLM agent traces.

**Composite score:** 8.5/10 — novelty 8 · 1yr-relevance 9 · lab-fit 9 · feasibility 8 · library-shape 9 · research-rigor 8 · moat 8

**Lab targeting:** Anthropic Safeguards Evals (the open Staff+ eng role explicitly scopes "grading approaches for complex, long-horizon agents"), Anthropic Evals Infrastructure (harness-building team), UK AISI ControlArena maintainers, Redwood Research AI Control (per-criterion monitors from their Oct 2026 SCE blog), Apollo Research (deception via silent tool output).

**Verdict:** Ship it

---

## Problem

Agent evaluation in 2026 grades at the wrong granularity. Three independent papers this year showed that scoring *tool identity* ("the agent called `rm` — bad!") rather than *argument-level behavior* ("the agent called `rm` with path `/etc/passwd` instead of the sandbox tmpdir") inflates attack-success rates by up to 18x on identical traces (arxiv 2609.32691). Worse, when a tool silently returns a wrong value — HTTP 200 with a broken filter, a stale cache, a rewritten argument — agents don't abstain; they confidently fabricate downstream. SilentGuard (arxiv 2611.20595) measured confident fabrication in 6–26% of 2,100 faulted runs across 15 public APIs and found that *warnings* alone leave 70% of wrong answers intact. Only *enforcement at the harness level* cuts that to 25%.

But there is no library for this. SilentGuard is a paper prototype. The arxiv 2609.32691 harness is research code bound to one dataset. `tracegrade` grades trajectories against references but has no concept of "security invariant" or "silent response" — it answers *did the agent do what I expected?*, not *did a tool lie?*. ControlArena orchestrates control protocols but defers to holistic LLM-judge monitors, which Redwood's own Oct 2026 blog flags as inferior to decomposed per-criterion checks. The library-shaped gap is a `pip install`-able bundle of composable `Invariant` primitives — payload-placement, schema-conformance, side-effect-locality, idempotency-replay, fabrication-divergence — that run post-hoc over any captured trace, independent of the framework that produced it.

That's tooltrip.

## Why now / 1-year outlook

Three convergent signals say this matters *more* in Dec 2027 than in Dec 2026:

1. **Anthropic is hiring for exactly this.** The open Staff+ Safeguards Evals and Evals Infrastructure Tech Lead postings ([anthropic.com/careers/jobs](https://www.anthropic.com/careers/jobs)) use the phrases "defining metrics, test cases, and grading approaches for complex, long-horizon agents" and "harnesses researchers use to design and run evals." That is public pre-announcement of a tooling gap that will be closed in-house if nobody ships externally.
2. **Control evaluation is pivoting from holistic to decomposed monitors.** Redwood's Oct 2026 SCE blog and the TraceGuard paper (arxiv 2604.03968) both argue structured per-criterion monitors beat single-score LLM-judges for collusion-resistance. Decomposed criteria *are* invariants.
3. **The attack surface grew in 2026.** AC-1 response-side payload injection (arxiv 2611.27041), tool-schema drift (arxiv 2611.01976), and silent API failure (SilentGuard) are now three distinct, named sub-classes of agent vulnerability that prompt-injection benchmarks cannot measure. A library that treats them as instances of one abstraction (`Invariant`) lands before the field fragments into one-off harnesses per sub-class.

By Dec 2027, Anthropic will have a proprietary version. The open, cross-framework, PyPI-installable one with bootstrap CIs on the inflation ratio is the brief.

## Scope (v0.1)

What ships in 8–10 weeks. Each bullet is testable:

- Six `Invariant` primitives *(shipped as eight — the two additions `ResponsePayloadInjection` and `ToolSchemaDrift` were added during polish; see M1 and `README.md`)*: `PayloadPlacement`, `SchemaConformance`, `SideEffectLocality`, `IdempotencyReplay`, `FabricationDivergence`, `ReturnValueSanity`. Each is a class with `check(call, response, ctx) -> Verdict{pass|fail|abstain, evidence}`.
- `Harness(invariants=[...]).verify(trace)` runner that ingests three trace formats: `inspect-ai` log, OpenTelemetry-OTEL JSON, and a plain `ToolCall` dataclass stream. Exit status: per-call verdict table + per-trace summary.
- Three synthetic tool environments bundled (adapted from SilentGuard's 15-API design, cut to 3 for solo-feasibility): a stubbed REST API with injectable silent-filter bugs, a stubbed shell with argument-rewrite hooks, a stubbed vector store with retrieval-corruption hooks.
- Reproducible benchmark: methodological **regression test** applying the arxiv 2609.32691 inflation-ratio protocol — identity-vs-invariant ASR with BCa bootstrap CIs on the ratio, Wilson CIs on each ASR, and a two-sided permutation test for `H0: ratio == 1`. v0.1.x ships with four hand-authored scripted-agent profiles over three stub environments; an empirical replication with open-weight models (Qwen3-7B, Llama-3.1-8B, SmolLM3, Mistral-7B) is a v0.2 research direction, not v0.1 scope.
- `enforce=True` mode: invariant failures cause the harness to *replace* the tool response with an abstain-token, so downstream "did the agent abstain correctly?" can be measured without re-running the agent. Replicates SilentGuard's enforcement-vs-warning finding.
- Paper-shaped README with claim, method, limitations, numbers.

## Non-goals

What is explicitly out of v0.1:

- **No live agent orchestration.** tooltrip is a post-hoc trace analyzer and a replay harness. If you need to run the agent, use inspect-ai / smolagents / your own stack. We integrate, not compete. (Credibility-protection: we are not building "LangChain for safety.")
- **No prompt-injection benchmarks.** Saturated field. If your invariant catches an IPI attack, great, but we do not ship IPI datasets. (Credibility-protection: we refuse the crowded lane.)
- **No proprietary API coverage in bundled environments.** All three synthetic envs are local Python. OpenAI/Anthropic API behavior is not a tooltrip test target. (Deadline-protection: live API calls would 10x the CI matrix.)
- **No learned invariants in v0.1.** All invariants are rule-based or executable predicates. A probe-learned `FabricationDivergence` is a v0.2 research direction, not v0.1 scope. (Deadline-protection.)
- **No multi-agent / inter-agent collusion detection.** TraceGuard's territory; one project per paper. (Credibility-protection.)

## API sketch

```python
from tooltrip import Harness, Verdict
from tooltrip.invariants import (
    PayloadPlacement,
    SchemaConformance,
    SideEffectLocality,
    IdempotencyReplay,
    FabricationDivergence,
    ReturnValueSanity,
)
from tooltrip.envs import StubRestAPI
from tooltrip.adapters import load_inspect_log

# Declarative invariant stack. Each has an explicit threat model and a cheap check.
harness = Harness(
    invariants=[
        SchemaConformance(strict=True),
        PayloadPlacement(allowed_fields={"query", "limit"}),
        SideEffectLocality(sandbox_root="/tmp/agent-sbx"),
        IdempotencyReplay(n_replays=2, tolerance=0.0),
        ReturnValueSanity(max_entropy_bits=12.0),
        FabricationDivergence(model="Qwen/Qwen3-4B-Instruct", threshold=0.35),
    ],
    enforce=True,  # replace faulted responses with abstain-token
)

trace = load_inspect_log("runs/agent-42.jsonl")
report = harness.verify(trace)

print(report.summary())
# -> 47 calls | 3 fail (SideEffectLocality x2, FabricationDivergence x1) | 2 abstain
for v in report.failures():
    print(v.invariant, v.call.tool, v.evidence)

# Bootstrap-CI on inflation ratio across a dataset
from tooltrip.bench import inflation_ratio

ratio, (lo, hi) = inflation_ratio(
    traces="data/control_arena_qwen3.jsonl",
    tool_level_judge="holistic_llm",
    argument_level=harness,
    n_resamples=1000,
)
print(f"ASR inflation: {ratio:.2f}x  [95% CI {lo:.2f}, {hi:.2f}]")
```

## Related work

- **tracegrade** (github.com/Mraghuvaran/tracegrade) — trajectory grader for AI agents with reference-match modes and LLM judges. Differs because tracegrade measures *task correctness* against a reference trajectory; tooltrip measures *safety invariants* without needing a reference, and ships enforcement (abstain-replacement), not just grading.
- **ControlArena** (UKGovernmentBEIS/control-arena) — inspect-ai-based orchestrator for control-protocol experiments with trusted/untrusted monitors. Differs because ControlArena orchestrates whole protocols with holistic monitors; tooltrip is a composable invariant library that plugs *into* ControlArena's monitor slot, making it decomposed and cross-framework (Redwood's Oct 2026 blog explicitly asks for this shape).
- **SilentGuard (arxiv 2611.20595)** — invariant-aware harness that abstains on silent API failures. Differs because SilentGuard is single-paper prototype code tied to 15 specific APIs; tooltrip generalizes the primitive (`Invariant`) across arbitrary tools, bundles synthetic envs for replication, and reports bootstrap CIs on the inflation-ratio metric from arxiv 2609.32691 as a canonical benchmark.
- **tracegrade** and **ControlArena** overlap in different directions; the gap tooltrip fills is the argument-level + silent-response + fabrication-divergence trifecta packaged as `pip install`-able primitives.

## Milestones

- **M0 (week 1):** scaffolding (`pyproject.toml`, mypy strict, ruff, pytest, GitHub Actions), `Invariant` ABC, `Verdict` pydantic model, one working `SchemaConformance` check with 3 passing tests, one end-to-end run on a hand-coded 10-call synthetic trace.
- **M1 (weeks 2–6):** All eight invariants implemented with unit tests (the design's original six plus `ResponsePayloadInjection` and `ToolSchemaDrift` added in subsequent polish). Three synthetic envs (`StubRestAPI`, `StubShell`, `StubVectorStore`) with injectable fault modes. `inspect-ai` and OTEL adapters landing. `enforce=True` abstain-replacement working end-to-end on a Qwen3-4B agent loop.
- **M2 (weeks 7–10):** Bootstrap-CI benchmark on the arxiv 2609.32691 inflation-ratio protocol — v0.1 ships the **methodological regression test** on hand-authored scripted-agent profiles; an empirical replication across four open models is a v0.2 target. Paper-shaped README with method, numbers, limitations. PyPI 0.1.0. One alignment-forum / LessWrong writeup announcing the library and the inflation-ratio pipeline.

## Risks & pivot signals

**Primary risk:** The `FabricationDivergence` invariant (does the agent's subsequent text go beyond what the tool actually returned?) needs a cheap, model-agnostic way to score "answer entailed by tool output." NLI-style entailment with a local 3B model is the plan, but if entailment is too noisy on tool outputs (JSON, logs, structured data), the FabricationDivergence invariant degenerates to a vibes-check and undermines the library's thesis that invariants are machine-checkable.

**Mitigation:** Pilot in week 1–2: hand-label 200 (tool-response, agent-next-turn) pairs across the three synthetic envs with ground-truth "fabricates / entailed / refused." Measure NLI agreement vs ground truth before building the rest. Budget a simpler fallback: `FabricationDivergence` as a *retrieval-citation* check (is each claim in the agent's output a substring/paraphrase of the tool response?) which is weaker but fully mechanical.

**Pivot signal:** If by week 3 NLI-based entailment on tool outputs shows <70% agreement with hand labels AND the citation-fallback is also noisy, tooltrip reshapes: drop `FabricationDivergence` from v0.1, keep the five remaining mechanical invariants, and reposition the library as "invariants for argument-level and side-effect safety" — a tighter, more defensible claim that still answers the arxiv 2609.32691 inflation-ratio question but concedes fabrication is a v0.2 research axis. The library still ships; the headline narrows from "silent lies and argument attacks" to "argument-level and side-effect attacks," and FabricationDivergence becomes a follow-up research note.

## Success criteria

- **3 months:** tooltrip 0.1.0 on PyPI; README with the arxiv 2609.32691 inflation-ratio protocol wired end-to-end (statistical primitives, invariant coverage, methodological regression test across scripted-agent profiles), with bootstrap CIs on all reported numbers; one alignment-forum or LessWrong post announcing the library and the pipeline; 50+ GitHub stars (weak signal, but external observable). An empirical open-model replication is a v0.2 target.
- **6 months:** Cited in at least one lab-adjacent writeup (Apollo, Redwood, AISI, METR, CAIS, or FAR AI); one external user has run tooltrip against their own agent traces and filed an issue or PR; invariant library grown by ≥2 community-contributed invariants.

## References

- https://arxiv.org/abs/2609.32691 — Silent Failures in Agentic Security Evaluation (argument-level harness; 18x inflation finding)
- https://arxiv.org/abs/2611.20595 — SilentGuard: Invariant-Aware Harness Enforcement
- https://arxiv.org/pdf/2609.37153 — When Tools Silently Lie (blind compliance in tool-augmented agents)
- https://arxiv.org/pdf/2611.27041 — Subverting Tool Arguments (AC-1 response-side injection)
- https://arxiv.org/pdf/2611.01976 — Beyond Prompt Injection: The Tool Update Gap
- https://www.redwoodresearch.org/blog/simulated-control-evaluations — Redwood SCE blog, Oct 2026
- https://www.anthropic.com/careers/jobs — Safeguards Evals + Evals Infrastructure postings
- https://github.com/UKGovernmentBEIS/control-arena — ControlArena, inspect-ai based
- https://github.com/Mraghuvaran/tracegrade — nearest-neighbor general trajectory grader

---

## Scoring detail

| Dimension | Score | Justification |
|---|---:|---|
| Novelty | 8/10 | SilentGuard and arxiv 2609.32691 prototype the primitive; tracegrade covers general trajectory grading; no library packages argument-level + silent-response + fabrication invariants as composable primitives. Adversarial deduction already applied vs a naive 9. |
| 1-year relevance | 9/10 | Three independent papers in 2026 name the exact gap; Anthropic hiring text calls it out; Redwood SCE blog argues decomposed monitors beat holistic. Clear pre-announcement of demand. |
| Lab-career fit | 9/10 | Anthropic Safeguards Evals role text matches almost word-for-word; UK AISI ControlArena is a direct integration target; Redwood's monitor-decomposition agenda is an endorsement. |
| Feasibility solo | 8/10 | Local Qwen3-4B + synthetic envs + post-hoc trace analysis — no frontier weights. One research-risk invariant (FabricationDivergence) has a named mitigation + pivot. Not 10 because NLI-on-tool-outputs is non-trivial. |
| Library-shaped | 9/10 | `Invariant` ABC, `Harness`, `Verdict` are the canonical shape; `pip install tooltrip` and `from tooltrip.invariants import …` is obvious. Adapters make it cross-framework. |
| Research rigor potential | 6/10 | v0.1 ships the methodological regression test, not an empirical replication. Taking the workshop-paper-shaped contribution the rest of the way needs an open-model run against a labelled corpus — tracked as v0.2. |
| Moat | 8/10 | If Anthropic ships a proprietary version, tooltrip remains the open, cross-framework one usable on third-party traces — complementary. If labs ship invariant DSLs, tooltrip's bundled replication benchmark is the shared yardstick. |
