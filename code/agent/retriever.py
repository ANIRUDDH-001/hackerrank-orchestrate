from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from corpus.index import CorpusIndex, SearchResult
from corpus.loader import Domain

from agent.classifier import ClassificationResult

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """
    Output of the retriever. Passed to the responder and the router's Layer 2 check.
    """
    results: list[SearchResult]     # Ordered list of top-k search results
    top_score: float                # Highest BM25 score (0.0 if no results)
    domain_used: Domain             # Domain that was actually searched
    fallback_used: bool             # True if we fell back from domain-filtered to cross-domain
    query_used: str                 # The actual query string sent to BM25


DEFAULT_TOP_K = int(os.environ.get("SENTINEL_TOP_K", "5"))
FALLBACK_SCORE_THRESHOLD = 0.05    # If domain-filtered top score < this, try cross-domain fallback


def retrieve(
    classification: ClassificationResult,
    index: CorpusIndex,
    top_k: int = DEFAULT_TOP_K,
) -> RetrievalResult:
    """
    Retrieve the most relevant corpus chunks for a classified ticket.

    Strategy:
    1. Use classification.search_query (always English) as the BM25 query
    2. Search within the classified domain first
    3. If top score < FALLBACK_SCORE_THRESHOLD, retry without domain filter
    4. Return results with scores for the router's Layer 2 check

    Args:
        classification: Output from classifier.classify_ticket()
        index: The loaded CorpusIndex
        top_k: Number of results to retrieve

    Returns:
        RetrievalResult with results, top_score, domain_used, fallback_used, query_used
    """
    query = classification.search_query.strip() or classification.product_area_hint.strip() or "general support"
    domain = classification.domain if classification.domain != "unknown" else None

    # ── Step 1: Domain-filtered search ───────────────────────────────────────
    results = index.search(query, top_k=top_k, domain=domain)
    top_score = results[0].score if results else 0.0
    fallback_used = False

    logger.debug(
        f"Domain search ({domain}): query='{query[:60]}' "
        f"top_score={top_score:.3f} results={len(results)}"
    )

    # ── Step 2: Cross-domain fallback ─────────────────────────────────────────
    if top_score < FALLBACK_SCORE_THRESHOLD and domain is not None:
        logger.info(
            f"Domain search score {top_score:.3f} below threshold {FALLBACK_SCORE_THRESHOLD:.3f}, "
            "trying cross-domain fallback"
        )
        fallback_results = index.search(query, top_k=top_k, domain=None)
        fallback_top = fallback_results[0].score if fallback_results else 0.0

        if fallback_top > top_score:
            results = fallback_results
            top_score = fallback_top
            fallback_used = True
            logger.info(f"Cross-domain fallback improved score to {top_score:.3f}")
        else:
            logger.info("Cross-domain fallback did not improve results, keeping domain results")

    return RetrievalResult(
        results=results,
        top_score=top_score,
        domain_used=domain or "unknown",
        fallback_used=fallback_used,
        query_used=query,
    )


def format_context_for_llm(retrieval: RetrievalResult, max_chunks: int = 3) -> str:
    """
    Format the top retrieved chunks into a context string for the LLM responder.
    Includes source references for citation in justification field.

    Args:
        retrieval: Output from retrieve()
        max_chunks: Maximum number of chunks to include in context (default 3)

    Returns:
        Formatted string ready to inject into the LLM prompt
    """
    if not retrieval.results:
        return "No relevant support documentation found."

    chunks = retrieval.results[:max_chunks]
    parts = []

    for i, result in enumerate(chunks, 1):
        chunk = result.chunk
        parts.append(
            f"--- SOURCE {i}: {chunk.source_ref} ---\n"
            f"Document: {chunk.doc_id}\n"
            f"Product area: {chunk.product_area}\n"
            f"Score: {result.score:.3f}\n"
            f"{chunk.text}\n"
        )

    return "\n".join(parts)
