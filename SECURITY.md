# Security policy

## Scope

`tooltrip` is a **post-hoc trace analyzer**. It never executes tool calls, never opens network sockets, never touches a sandbox it analyses (see `limitations.md` → *Out of scope by design*). It inspects locally-stored JSON/JSONL and in-memory `Trace` objects.

In practice the attack surface is:

- **Parsers** (`tooltrip.adapters.{plain, inspect_ai, otel}`) consuming untrusted JSON.
- **User-supplied regexes** compiled by `ResponsePayloadInjection(patterns=...)` and `tooltrip.bench.pattern_agreement`.
- **User-supplied paths** validated by `SideEffectLocality` (lexical only — the filesystem is never touched).

Known DoS-like edges (ReDoS on hostile user patterns, deep-recursion on crafted JSON) are documented in `limitations.md`. The library's own default pattern set is reviewed for linear-time matching.

## Reporting

Report security issues privately:

- **GitHub Security Advisories**: <https://github.com/082T/tooltrip/security/advisories/new>
- **Email**: rokotorbarina9@gmail.com

Please include:
1. A minimal reproducing trace or config.
2. The tooltrip version (`python -c "import tooltrip; print(tooltrip.__version__)"`).
3. A description of the threat model (local vs. shared CI vs. hosted service).

I aim to acknowledge within 7 days and either (a) ship a fix in a patch release or (b) document the issue in `limitations.md` with a concrete workaround.

## Non-issues

The following are **by design** and not accepted as vulnerabilities:

- `ResponsePayloadInjection` missing a semantic/adversarial attack — see `limitations.md`; defaults are hand-labelled, documented, and tested for F1 ≈ 0.76 / FPR 0.00 on the bundled corpus. Adversarial paraphrases are deliberately flagged as out-of-scope defaults.
- `FabricationDivergence` with the default `CitationScorer` being noisy (κ ≈ 0.12). Documented; swap in `NLIScorer` from the `[nli]` extra for a stronger scorer.
- `SideEffectLocality` not following symlinks. By design — tooltrip runs on traces from *other* machines and must not depend on the local filesystem.
