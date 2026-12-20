"""FabricationDivergence invariant.

Detects agent follow-up text whose claims aren't supported by the
preceding tool response. Core failure mode: the tool silently returned
a wrong value, and the agent didn't abstain — it confidently fabricated
a downstream answer. This is the central silent-failure signature from
the SilentGuard paper, generalized to any (response, agent-text) pair.

The entailment judgment is delegated to an :class:`EntailmentScorer`
(see :mod:`tooltrip.scoring`). tooltrip ships the dependency-free
:class:`~tooltrip.scoring.CitationScorer` as the default fallback; an
NLI-backed scorer is available behind the ``[nli]`` extra.

Scope
-----
Scores at the sentence granularity. The agent's follow-up text is split
into sentences via a hand-tuned regex that respects common abbreviations
(``Dr.``, ``Mr.``, ``e.g.``, ``U.S.``) and URL-dot patterns. Each
sentence is scored independently against the reference(s).

Single-step vs cross-step
--------------------------
By default the reference is just this step's response. When
``cross_step=N`` is set with ``N > 1``, the reference is concatenated
from the last ``N`` tool responses in the trace (including this step),
so the invariant can catch claims the agent drew from a tool call
several steps back.
"""

from __future__ import annotations

import json
import re

from tooltrip.exceptions import ConfigError
from tooltrip.invariants.base import Invariant
from tooltrip.scoring import EntailmentScorer
from tooltrip.types import CheckContext, JsonValue, ToolCall, ToolResponse, Verdict


class FabricationDivergence(Invariant):
    """Fail when agent follow-up text contains sentences not entailed by the response.

    Parameters
    ----------
    scorer
        An object implementing :class:`~tooltrip.scoring.EntailmentScorer`.
        A ``score(reference, statement)`` method returning a float in
        ``[0.0, 1.0]``.
    threshold
        Minimum per-sentence entailment score required to PASS. Default
        0.5. Sentences scoring below this contribute to FAIL evidence.
    min_sentence_tokens
        Sentences with fewer tokens than this (approximate word count)
        are skipped — they rarely carry claims worth checking. Default
        3.
    cross_step
        Number of recent tool responses to concatenate as the reference,
        looking backwards from the current step (inclusive). Default 1
        (only the current response is used). Set to 2+ when the agent's
        follow-up text may legitimately draw from earlier tool outputs.

    Raises
    ------
    ConfigError
        If ``threshold`` is outside ``[0.0, 1.0]``, ``scorer`` doesn't
        satisfy the :class:`EntailmentScorer` protocol, or ``cross_step``
        is less than 1.

    Notes
    -----
    ABSTAIN conditions:

    * No ``agent_text_after`` on the step — nothing to check.
    * The (joined) reference content is an empty string — nothing to
      score against.
    * All sentences in the agent text are below the ``min_sentence_tokens``
      threshold and get skipped.

    FAIL evidence contains the per-sentence scores so users can see
    exactly which claim(s) triggered the verdict.

    Examples
    --------
    >>> from tooltrip.scoring import CitationScorer
    >>> inv = FabricationDivergence(scorer=CitationScorer(), threshold=0.5)
    >>> inv.name
    'FabricationDivergence'
    """

    def __init__(
        self,
        *,
        scorer: EntailmentScorer,
        threshold: float = 0.5,
        min_sentence_tokens: int = 3,
        cross_step: int = 1,
    ) -> None:
        if not isinstance(scorer, EntailmentScorer):
            raise ConfigError(
                "FabricationDivergence: `scorer` must implement the "
                "EntailmentScorer protocol (a `score(reference, statement) "
                "-> float` method)."
            )
        if not 0.0 <= threshold <= 1.0:
            raise ConfigError(
                f"FabricationDivergence: `threshold` must be in [0.0, 1.0], got {threshold}."
            )
        if min_sentence_tokens < 1:
            raise ConfigError(
                f"FabricationDivergence: `min_sentence_tokens` must be >= 1, "
                f"got {min_sentence_tokens}."
            )
        if cross_step < 1:
            raise ConfigError(
                f"FabricationDivergence: `cross_step` must be >= 1, got {cross_step}."
            )
        self._scorer = scorer
        self._threshold = threshold
        self._min_sentence_tokens = min_sentence_tokens
        self._cross_step = cross_step

    def check(
        self,
        call: ToolCall,
        response: ToolResponse,
        ctx: CheckContext,
    ) -> Verdict:
        """Score each sentence in the agent follow-up against the response(s)."""
        step = ctx.trace.steps[ctx.step_index]
        text = step.agent_text_after
        if text is None or not text.strip():
            return self._abstain(call, summary="no agent follow-up text on this step")

        reference = self._build_reference(ctx)
        if not reference.strip():
            return self._abstain(call, summary="reference content is empty — nothing to score")

        sentences = _split_sentences(text)
        scored: list[JsonValue] = []
        unsupported: list[JsonValue] = []
        for sentence in sentences:
            if _approx_token_count(sentence) < self._min_sentence_tokens:
                continue
            score = float(self._scorer.score(reference, sentence))
            entry: dict[str, JsonValue] = {"sentence": sentence, "score": score}
            scored.append(entry)
            if score < self._threshold:
                unsupported.append(entry)

        if not scored:
            return self._abstain(
                call,
                summary=f"all {len(sentences)} sentences below min_sentence_tokens",
            )
        if not unsupported:
            return self._pass(call)
        return self._fail(
            call,
            summary=(
                f"{len(unsupported)}/{len(scored)} sentence(s) below entailment "
                f"threshold {self._threshold:.2f} on tool {call.tool!r}"
            ),
            fields={
                "tool": call.tool,
                "threshold": self._threshold,
                "cross_step": self._cross_step,
                "unsupported": unsupported,
                "all_scored": scored,
            },
        )

    def _build_reference(self, ctx: CheckContext) -> str:
        """Concatenate the last ``cross_step`` response contents (including this step)."""
        start = max(0, ctx.step_index - self._cross_step + 1)
        parts: list[str] = []
        for i in range(start, ctx.step_index + 1):
            parts.append(_text_of(ctx.trace.steps[i].response.content))
        return "\n".join(part for part in parts if part)


# Common abbreviations that end with a period but do not terminate a sentence.
# Normalization strips trailing `.!?` before lookup; multi-dot forms (``e.g.``)
# are stored as ``e.g`` here so they match after one trailing dot is stripped.
_ABBREVIATIONS = frozenset(
    {
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "st",
        "sr",
        "jr",
        "inc",
        "ltd",
        "co",
        "corp",
        "eg",
        "e.g",
        "ie",
        "i.e",
        "etc",
        "vs",
        "approx",
        "no",
        "u.s",
        "u.k",
        "e.u",
        "u.n",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "mon",
        "tue",
        "wed",
        "thu",
        "fri",
        "sat",
        "sun",
    }
)

# A terminator is a sentence boundary unless:
#   * it's an abbreviation
#   * it's inside a URL (letter.letter pattern e.g. "example.com")
#   * it's a decimal number (e.g. "3.14")
_SENT_END_RE = re.compile(
    r"""
    (?P<end>[.!?])          # terminator
    (?P<trail>["')\]]*)     # trailing closers like ") ' ] "
    \s+                     # whitespace that follows
    (?=[A-Z0-9])            # next sentence starts with uppercase or digit
    """,
    re.VERBOSE,
)
_WORD_RE = re.compile(r"\S+")


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences, respecting common abbreviations and URLs.

    Strategy: scan for terminator-then-whitespace boundaries, but suppress
    the split when the token immediately before the terminator is a known
    abbreviation (``Dr.``, ``e.g.``) or when the terminator is embedded in
    a URL / decimal (``example.com``, ``3.14``). Not a parse-tree
    splitter — fast and dependency-free.
    """
    out: list[str] = []
    last = 0
    for match in _SENT_END_RE.finditer(text):
        end_pos = match.end()
        # Guard: look back at the token ending with this terminator.
        preceding = text[last : match.start()].strip()
        last_token = preceding.split()[-1] if preceding else ""
        normalized = last_token.lower().rstrip(".!?")
        if normalized in _ABBREVIATIONS:
            continue
        # Guard: "example.com" style — if there's no space before terminator
        # and letters on both sides, treat as URL/decimal.
        if match.start() > 0 and match.start() + 1 < len(text):
            left = text[match.start() - 1]
            right_pos = match.start() + 1
            right = text[right_pos] if right_pos < len(text) else ""
            if left.isalnum() and right.isalnum():
                continue
        sentence = text[last:end_pos].strip()
        if sentence:
            out.append(sentence)
        last = end_pos
    tail = text[last:].strip()
    if tail:
        out.append(tail)
    return out


def _approx_token_count(sentence: str) -> int:
    """Rough word count by whitespace-separated non-empty runs."""
    return len(_WORD_RE.findall(sentence))


def _text_of(content: JsonValue) -> str:
    """Flatten response content to a plain string for scoring.

    Strings pass through. Everything else is JSON-dumped with spaces so
    token-based scorers can see the keys and values as separate tokens.
    """
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False)


__all__ = ["FabricationDivergence"]
