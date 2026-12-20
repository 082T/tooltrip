# CLAUDE.md — codebase invariants for future maintainers

This file captures the **non-obvious rules the code expects**, so you don't rediscover them by breaking tests.

## Adding a new invariant touches EIGHT files

Miss any one of these and you ship a half-implemented invariant:

**Code (3 files)**:
1. `src/tooltrip/invariants/<name>.py` — the class. Subclass `Invariant`, implement `check()`, build verdicts via `self._pass` / `self._fail` / `self._abstain`.
2. `src/tooltrip/invariants/__init__.py` — re-export the class and add it to `__all__`.
3. `src/tooltrip/_config.py` + `src/tooltrip/__main__.py:_harness_from_validated` — add a `<Name>Config(_Forbid)` pydantic model, a field on `HarnessConfig`, and the config→instance translation. (Exception: `FabricationDivergence` takes a Python-level `scorer` object and is deliberately not configurable from JSON.)

**Tests (2 files)**:
4. `tests/unit/test_<name>.py` — at least PASS / FAIL / ABSTAIN coverage + `check_invariant(YourInvariant(...))` smoke.
5. `tests/property/test_invariant_properties.py` — if there's a structural property worth property-testing (sentence splitter, walker, anchor, bounds).

**Docs (3 files)**:
6. `README.md` — add a row to the invariant table.
7. `limitations.md` — add a per-invariant section listing the known tradeoffs.
8. `CHANGELOG.md [Unreleased]` — add a bullet under `### Added`.

## `Invariant.name` is auto-set from `__class__.__name__`

`src/tooltrip/invariants/base.py:__init_subclass__` assigns `cls.name = cls.__name__`. Two invariants with the same class name in a single `Harness` is a `ConfigError` by design — see `src/tooltrip/core.py`'s duplicate-name check.

## Pydantic models are frozen + `extra="forbid"`

Every trace / verdict / config model inherits from `_Frozen` (in `types.py`) or `_Forbid` (in `_config.py`). Do not loosen this without replacing the structural guarantee — several invariants assume `Trace` is immutable during `Harness.verify`.

## `Harness.verify` must not mutate its inputs

Invariants build verdicts from `(call, response, ctx)` without touching the trace. `replace_faulted_responses` returns a *new* `Trace`. Keep this contract: a lot of tests verify the input is byte-identical after `verify`.

## Statistical pipeline conventions

Primitives live in `src/tooltrip/stats.py` (public). Orchestration lives in `src/tooltrip/bench/inflation_ratio.py`. The split is load-bearing: do not move the primitives back into `bench/` — users import `from tooltrip.stats import wilson_ci` without wanting the benchmark harness.

- **Wilson CIs** (`stats.wilson_ci`) on per-grader Bernoulli ASRs — exact in the tails where percentile bootstrap collapses.
- **BCa bootstrap** (`stats.ratio_bootstrap_ci`) on the ratio, with half-weight tie correction in `z0` (Efron 1987) and percentile fallback when the jackknife is degenerate.
- **Permutation test** on `|log(ratio)|` (`stats.permutation_test_log_ratio`) — symmetric statistic under exchangeability.
- **Holm step-down** correction in `replication.holm_bonferroni` for the 4-profile family.
- **Ceiling percentile** indexing `ceil(q*n) - 1`, not `int(q*n)`.

Do not swap percentile-method back in without updating all tests and docs.

## Cross-OS absolute-path check

Python 3.13 on Windows tightened `os.path.isabs`. `SideEffectLocality` uses `_is_absolute_cross_platform` so `/sandbox`-style roots still work on Windows — traces come from other machines. Do not revert to raw `os.path.isabs`.

## Four gates must pass locally before pushing

```bash
ruff check . && ruff format --check .
mypy
pytest --cov --cov-branch --cov-fail-under=90
python -m build && twine check dist/*  # pre-release only
```

CI runs the same matrix on Linux × macOS × Windows × Python 3.11 / 3.12 / 3.13.

## File-naming conventions

- Benchmarks that produce a markdown table live in `src/tooltrip/bench/<name>.py` and ship both a `main()` entry point and a `tooltrip <subcommand>` wiring in `__main__.py`.
- Realistic adapter fixtures live under `tests/data/*_realistic.json`.
- Labelled datasets live under `tests/data/*.jsonl`.
