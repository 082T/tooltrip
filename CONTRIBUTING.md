# Contributing to tooltrip

Short conventions for contributors. For a tour of the design rationale, read [`design.md`](design.md); the bar for code additions is captured in the five **Design principles** below.

## Development setup

```bash
git clone https://github.com/082T/tooltrip
cd tooltrip
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e '.[dev]'
pre-commit install
```

## Six gates (all must pass locally; CI blocks on them too)

```bash
ruff check .                   # (1) lint
ruff format --check .          # (2) formatting
mypy                           # (3) type-check (strict)
pytest --cov --cov-branch --cov-fail-under=90   # (4) tests + (5) ≥90% coverage
python -m build && twine check dist/*            # (6) sdist + wheel build
```

CI runs all six on Python 3.11 / 3.12 / 3.13 across Linux + Windows + macOS on every PR, and on every tag push before publishing.

## Adding an invariant

1. New file: `src/tooltrip/invariants/<your_invariant>.py`
2. Subclass `Invariant`, implement one `check(call, response, ctx) -> Verdict`.
3. Build verdicts via `self._pass(call)`, `self._fail(call, summary, fields=...)`, `self._abstain(call, summary)`. These enforce the contract.
4. Re-export from `src/tooltrip/invariants/__init__.py`.
5. Tests in `tests/unit/test_<your_invariant>.py`. Mirror the shape of `test_schema_conformance.py`.
6. Run `check_invariant(YourInvariant(...))` from `tooltrip.testing` as a smoke test — it exercises the ABC contract against a trivial trace.
7. Add an entry to `CHANGELOG.md` under `[Unreleased] → Added`.
8. Document any new tradeoffs or scope caveats in `limitations.md`.

## Adding an adapter

1. New file: `src/tooltrip/adapters/<format>.py`.
2. Expose `load_<format>(path) -> Trace` and (if symmetric) `save_<format>(trace, path) -> None`.
3. Raise `TraceParseError` with `file:line` locations on malformed input.
4. Round-trip at least one trace in tests.

## Design principles

- **One required method per base class.** Users should write ten lines and have something working.
- **Fail fast at construction.** Malformed config → `ConfigError`; never at `check()` time.
- **Pure functions over mutation.** `Harness.verify` and `replace_faulted_responses` never mutate inputs.
- **No `Any` in new code unless unavoidable** (pydantic surface is the exception).
- **Comment the *why*, not the *what*.** Well-named identifiers already document behavior.

## PR checklist

- [ ] All four gates pass locally
- [ ] New public symbols have docstrings with `Parameters`, `Raises`, `Examples`
- [ ] `CHANGELOG.md` updated under `[Unreleased]`
- [ ] If adding limitations, documented in `limitations.md`
- [ ] If adding a public symbol, exported from the relevant `__init__.py`

## Reporting issues

<https://github.com/082T/tooltrip/issues>. Include the invariant name, a minimal trace that reproduces the issue, and the verdict/evidence tooltrip produced.
