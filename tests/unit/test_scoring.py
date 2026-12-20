from __future__ import annotations

from tooltrip.scoring import CitationScorer, EntailmentScorer


class TestProtocol:
    def test_citation_scorer_satisfies_protocol(self) -> None:
        assert isinstance(CitationScorer(), EntailmentScorer)

    def test_arbitrary_score_method_satisfies_protocol(self) -> None:
        class MyScorer:
            def score(self, reference: str, statement: str) -> float:
                return 0.5

        assert isinstance(MyScorer(), EntailmentScorer)

    def test_missing_method_fails_protocol(self) -> None:
        class NotAScorer:
            def different_method(self, a: str, b: str) -> float:
                return 1.0

        assert not isinstance(NotAScorer(), EntailmentScorer)


class TestCitationScorer:
    def test_empty_statement_is_entailed(self) -> None:
        s = CitationScorer()
        assert s.score("some reference text", "") == 1.0

    def test_perfect_overlap_scores_one(self) -> None:
        s = CitationScorer()
        # All tokens in "Paris France" (len>=3) appear in the reference.
        assert s.score("the capital of France is Paris", "Paris France") == 1.0

    def test_zero_overlap_scores_zero(self) -> None:
        s = CitationScorer()
        assert s.score("France Paris Europe", "elephants mangoes typewriter") == 0.0

    def test_partial_overlap_ratio(self) -> None:
        s = CitationScorer()
        # Statement tokens >= 3 chars: "Berlin", "capital". One present, one not.
        score = s.score("the capital of France is Paris", "Berlin capital")
        assert score == 0.5

    def test_case_insensitive(self) -> None:
        s = CitationScorer()
        assert s.score("PARIS", "paris") == 1.0

    def test_short_tokens_ignored(self) -> None:
        s = CitationScorer(min_token_length=3)
        # "of" and "is" are too short; only "France" matters on statement side.
        assert s.score("France Paris", "France is of") == 1.0

    def test_min_token_length_param(self) -> None:
        s = CitationScorer(min_token_length=1)
        # With min=1, "is" counts and is not in reference.
        assert s.score("France Paris", "France is") == 0.5

    def test_empty_reference_zero_score_on_nonempty_statement(self) -> None:
        s = CitationScorer()
        assert s.score("", "anything meaningful here") == 0.0
