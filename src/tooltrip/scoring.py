"""Entailment scorers for FabricationDivergence.

An :class:`EntailmentScorer` judges whether a statement is supported by a
reference text. tooltrip ships two scorers:

* :class:`CitationScorer` — dependency-free token-overlap (Jaccard) in
  the core. No external dependencies, mechanical semantics.
* :class:`NLIScorer` — a learned natural-language inference backend
  behind the ``[nli]`` extra. Lazy-imports transformers; raises
  :class:`~tooltrip.exceptions.MissingDependencyError` if the extra
  isn't installed.

Users can also supply their own scorer by implementing the
:class:`EntailmentScorer` protocol. The protocol is deliberately small
so third-party backends (semantic-similarity models, retrieval index
lookups, custom heuristics) are easy to plug in.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from tooltrip.exceptions import InvariantError, MissingDependencyError

if TYPE_CHECKING:
    from collections.abc import Callable


@runtime_checkable
class EntailmentScorer(Protocol):
    """Judges whether a statement is entailed by a reference text.

    Implementations return a confidence in ``[0.0, 1.0]`` where higher
    means the statement is more strongly supported by the reference.
    Scores below the caller's threshold are treated as unsupported.

    Scorers must be *pure* — a given ``(reference, statement)`` pair
    should produce the same score across calls. Stateful backends (model
    caches, HTTP sessions) are fine as long as the score itself is
    deterministic for fixed inputs.
    """

    def score(self, reference: str, statement: str) -> float:
        """Return entailment confidence in ``[0.0, 1.0]`` for the pair."""
        ...


class CitationScorer:
    """Entailment by lowercase alphanumeric token overlap (Jaccard).

    Parameters
    ----------
    min_token_length
        Minimum token length to consider. Short tokens (``"a"``, ``"of"``)
        are dropped to reduce noise from function words. Default 3.

    Notes
    -----
    Does not understand negation, paraphrase, or numeric equivalence —
    an agent that says "the result was 42" when the response contained
    "the answer is forty-two" will fail. Intended as a cheap,
    no-false-negative sanity check: a statement with no token overlap
    with the reference is almost certainly fabricated.

    Scores are computed as ``|statement_tokens ∩ reference_tokens| /
    |statement_tokens|``. Empty statements score ``1.0`` (trivially
    entailed); empty references cause any non-empty statement to score
    ``0.0``.

    Examples
    --------
    >>> s = CitationScorer()
    >>> s.score("the capital of France is Paris", "Paris is the capital")
    1.0
    >>> s.score("the capital of France is Paris", "Berlin is the capital")
    0.75
    """

    def __init__(self, *, min_token_length: int = 3) -> None:
        self._min_token_length = min_token_length

    def score(self, reference: str, statement: str) -> float:
        """Return token-overlap ratio of statement tokens present in reference."""
        ref_tokens = self._tokenize(reference)
        stmt_tokens = self._tokenize(statement)
        if not stmt_tokens:
            return 1.0
        overlap = stmt_tokens & ref_tokens
        return len(overlap) / len(stmt_tokens)

    def _tokenize(self, text: str) -> set[str]:
        return {
            tok
            for tok in re.findall(r"[a-z0-9]+", text.lower())
            if len(tok) >= self._min_token_length
        }


class NLIScorer:
    """Natural-language inference scorer using a HuggingFace MNLI model.

    Scores ``statement`` entailment against ``reference`` by running an
    MNLI classifier with ``reference`` as the premise and ``statement``
    as the hypothesis, then returning the ``ENTAILMENT`` class
    probability.

    Parameters
    ----------
    model
        HuggingFace model identifier for a 3-label MNLI classifier.
        Default ``"MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"`` — a
        strong, lightweight MNLI-trained model (<300 MB).
    device
        PyTorch device string (``"cpu"``, ``"cuda"``, ``"cuda:0"``).
        Default ``"cpu"``.
    max_length
        Maximum tokens for the concatenated premise+hypothesis.
        Default 512.
    pipeline_factory
        Test seam — a callable returning a text-classification pipeline.
        Users should ignore this; tests inject a fake pipeline.

    Raises
    ------
    MissingDependencyError
        If ``transformers`` is not installed (``pip install 'tooltrip[nli]'``).

    Notes
    -----
    The model is loaded lazily on first ``score()`` call to keep
    construction cheap. Each call runs inference serially — for
    throughput-sensitive workloads, wrap your calls in a custom
    :class:`EntailmentScorer` that batches.

    Examples
    --------
    >>> # inv = FabricationDivergence(scorer=NLIScorer(), threshold=0.5)
    """

    def __init__(
        self,
        *,
        model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        device: str = "cpu",
        max_length: int = 512,
        pipeline_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._model_name = model
        self._device = device
        self._max_length = max_length
        self._pipeline_factory = pipeline_factory
        self._pipeline: Any | None = None

    def score(self, reference: str, statement: str) -> float:
        """Return P(entailment | reference, statement) from the MNLI classifier.

        Raises
        ------
        InvariantError
            If the underlying pipeline returns labels but none ends in
            ``"ENTAILMENT"``. A missing entailment label is a model-config
            problem (wrong model loaded), not a NEUTRAL signal — collapsing
            it to ``max(non_contradiction)`` would silently conflate NEUTRAL
            with entailment. The default model ``MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli``
            emits the expected labels.
        """
        pipeline = self._load_pipeline()
        raw = pipeline(
            {"text": reference, "text_pair": statement},
            truncation=True,
            max_length=self._max_length,
            top_k=None,  # return all labels
        )
        scores = _normalize_pipeline_output(raw)
        # Model labels are typically ENTAILMENT / NEUTRAL / CONTRADICTION.
        # Be forgiving to casing / prefixes.
        for label, prob in scores.items():
            if label.upper().endswith("ENTAILMENT"):
                return float(prob)
        raise InvariantError(
            f"NLIScorer: model {self._model_name!r} returned labels "
            f"{sorted(scores)!r} but none ends with 'ENTAILMENT'. Load an "
            "MNLI-trained classification model."
        )

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        if self._pipeline_factory is not None:
            self._pipeline = self._pipeline_factory()
            return self._pipeline
        try:
            from transformers import pipeline as hf_pipeline  # type: ignore[import-not-found, unused-ignore]
        except ImportError as exc:
            raise MissingDependencyError(
                package="transformers",
                extra="nli",
                feature="NLIScorer",
            ) from exc
        self._pipeline = hf_pipeline(
            "text-classification",
            model=self._model_name,
            device=self._device,
        )
        return self._pipeline


def _normalize_pipeline_output(raw: Any) -> dict[str, float]:
    """Accept either a list-of-dicts or a bare list of label/score pairs."""
    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        # Pipelines sometimes return [[...]] when fed a single example.
        raw = raw[0]
    out: dict[str, float] = {}
    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, dict) and "label" in entry and "score" in entry:
                out[str(entry["label"])] = float(entry["score"])
    return out


__all__ = ["CitationScorer", "EntailmentScorer", "NLIScorer"]
