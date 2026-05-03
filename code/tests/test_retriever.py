"""Tests for agent/retriever.py. Uses real corpus index if available; mocks if not."""
from __future__ import annotations

from unittest.mock import MagicMock

from agent.classifier import ClassificationResult
from agent.intent import IntentProfile
from agent.retriever import RetrievalResult, format_context_for_llm, retrieve
from corpus.chunker import Chunk
from corpus.index import SearchResult


def make_classification(domain="hackerrank", query="test expiry settings") -> ClassificationResult:
    return ClassificationResult(
        domain=domain, request_type="product_issue", risk_flags=[],
        language="en", detected_language_name="English",
        search_query=query, product_area_hint="screen",
        confidence=0.9, reasoning="test",
    )


def make_mock_index(scores_and_chunks) -> MagicMock:
    """Create a mock CorpusIndex that returns specified results."""
    mock_index = MagicMock()
    mock_results = []
    for i, (score, domain, title, text) in enumerate(scores_and_chunks):
        chunk = Chunk(
            chunk_id=f"test/doc.md__chunk_{i}",
            doc_id=f"test/doc_{i}.md",
            domain=domain,
            product_area="test/area",
            title=title,
            text=text,
            source_ref=f"{title} (test/area)",
        )
        mock_results.append(SearchResult(chunk=chunk, score=score, rank=i+1))
    mock_index.search.return_value = mock_results
    return mock_index


class TestRetrieve:
    def test_returns_retrieval_result(self):
        clf = make_classification()
        mock_index = make_mock_index([(0.5, "hackerrank", "Test Doc", "test content")])
        result = retrieve(clf, mock_index)
        assert isinstance(result, RetrievalResult)

    def test_top_score_matches_highest_result(self):
        clf = make_classification()
        mock_index = make_mock_index([
            (0.7, "hackerrank", "Doc A", "content a"),
            (0.3, "hackerrank", "Doc B", "content b"),
        ])
        result = retrieve(clf, mock_index)
        assert result.top_score >= 0.7

    def test_empty_results_gives_zero_score(self):
        clf = make_classification()
        mock_index = make_mock_index([])
        result = retrieve(clf, mock_index)
        assert result.top_score == 0.0
        assert result.results == []

    def test_fallback_triggered_on_low_score(self):
        clf = make_classification(domain="hackerrank")
        mock_index = MagicMock()
        # First call (domain-filtered): low score
        domain_results = [SearchResult(
            chunk=Chunk("id1", "d1", "hackerrank", "screen", "T", "low score doc", "T (screen)"),
            score=0.01, rank=1
        )]
        # Second call (cross-domain): better score
        fallback_results = [SearchResult(
            chunk=Chunk("id2", "d2", "claude", "privacy", "T2", "better doc", "T2 (privacy)"),
            score=0.5, rank=1
        )]
        mock_index.search.side_effect = [domain_results, fallback_results]
        result = retrieve(clf, mock_index)
        assert result.fallback_used is True
        assert result.top_score >= 0.5

    def test_unknown_domain_searches_all(self):
        clf = make_classification(domain="unknown")
        mock_index = make_mock_index([(0.4, "visa", "Visa Doc", "visa content")])
        result = retrieve(clf, mock_index)
        assert result.domain_used == "unknown"
        # With unknown domain, domain=None is passed to search
        mock_index.search.assert_called_with(clf.search_query, top_k=40, domain=None)

    def test_avoided_area_filtered_when_alternative_exists(self):
        clf = make_classification(query="hackerrank subscription payment billing refund")
        intent = IntentProfile(
            canonical_intent="hackerrank_billing_payment_refund",
            search_query=clf.search_query,
            product_area_hint="billing",
            must_include_terms=("billing", "payment", "refund"),
            avoid_areas=("greenhouse",),
            force_escalate_if_no_exact_evidence=True,
        )
        mock_index = MagicMock()
        mock_index.search.return_value = [
            SearchResult(
                chunk=Chunk("id1", "greenhouse.md", "hackerrank", "applicant-tracking-systems/greenhouse", "Greenhouse", "payment integration", "Greenhouse"),
                score=5.0,
                rank=1,
            ),
            SearchResult(
                chunk=Chunk("id2", "billing.md", "hackerrank", "settings/user-account-settings-and-preferences", "Billing", "subscription payment refund billing", "Billing"),
                score=3.0,
                rank=2,
            ),
        ]
        result = retrieve(clf, mock_index, intent_profile=intent, issue_text="payment issue")
        assert "greenhouse" not in result.results[0].chunk.product_area


class TestFormatContextForLlm:
    def test_returns_string(self):
        chunk = Chunk("id", "doc.md", "hackerrank", "screen", "Title", "Content text", "Title (screen)")
        sr = SearchResult(chunk=chunk, score=0.5, rank=1)
        retrieval = RetrievalResult(
            results=[sr], top_score=0.5,
            domain_used="hackerrank", fallback_used=False, query_used="test"
        )
        output = format_context_for_llm(retrieval)
        assert isinstance(output, str)
        assert "Title" in output
        assert "doc.md" in output

    def test_empty_results_returns_no_docs_message(self):
        retrieval = RetrievalResult(
            results=[], top_score=0.0,
            domain_used="unknown", fallback_used=False, query_used="test"
        )
        output = format_context_for_llm(retrieval)
        assert "No relevant" in output

    def test_max_chunks_respected(self):
        chunks = [
            SearchResult(
                chunk=Chunk(f"id{i}", f"doc{i}.md", "hackerrank", "area", f"T{i}", f"C{i}", f"T{i} (area)"),
                score=0.5 - i*0.1, rank=i+1
            )
            for i in range(5)
        ]
        retrieval = RetrievalResult(
            results=chunks, top_score=0.5,
            domain_used="hackerrank", fallback_used=False, query_used="test"
        )
        output = format_context_for_llm(retrieval, max_chunks=2)
        assert "SOURCE 1" in output
        assert "SOURCE 2" in output
        assert "SOURCE 3" not in output
