from __future__ import annotations

from agent.retriever import RetrievalResult
from agent.validator import validate_grounded_response
from corpus.chunker import Chunk
from corpus.index import SearchResult


def make_retrieval(text: str, score: float = 0.5) -> RetrievalResult:
    chunk = Chunk(
        chunk_id="hackerrank/doc.md__chunk_0",
        doc_id="hackerrank/doc.md",
        domain="hackerrank",
        product_area="screen",
        title="Doc",
        text=text,
        source_ref="Doc (screen)",
    )
    result = SearchResult(chunk=chunk, score=score, rank=1)
    return RetrievalResult(
        results=[result],
        top_score=score,
        domain_used="hackerrank",
        fallback_used=False,
        query_used="query",
    )


def test_validator_accepts_supported_response():
    retrieval = make_retrieval("See https://example.com/help or call +1 555 123 4567 for support.")
    validation = validate_grounded_response(
        response_text="See https://example.com/help or call +1 555 123 4567 for support.",
        product_area="screen",
        retrieval=retrieval,
        min_score=0.1,
    )
    assert validation.is_valid is True


def test_validator_rejects_unsupported_url():
    retrieval = make_retrieval("Use the support article in hackerrank/doc.md.")
    validation = validate_grounded_response(
        response_text="Visit https://not-in-docs.example.com for help.",
        product_area="screen",
        retrieval=retrieval,
        min_score=0.1,
    )
    assert validation.is_valid is False
    assert "unsupported URL" in validation.reason


def test_validator_rejects_unsupported_phone():
    retrieval = make_retrieval("No phone number appears in this document.")
    validation = validate_grounded_response(
        response_text="Call +1 303 967 1090 now.",
        product_area="screen",
        retrieval=retrieval,
        min_score=0.1,
    )
    assert validation.is_valid is False
    assert "phone number" in validation.reason
