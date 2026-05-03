from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from corpus.index import CorpusIndex, SearchResult
from corpus.loader import Domain

from agent.classifier import ClassificationResult
from agent.intent import DEFAULT_PROFILE, IntentProfile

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
    intent_profile: IntentProfile = DEFAULT_PROFILE,
    issue_text: str = "",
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
    candidate_k = max(top_k * 8, 30)
    results = index.search(query, top_k=candidate_k, domain=domain)
    results = _post_process_results(
        results=results,
        top_k=top_k,
        query=query,
        intent_profile=intent_profile,
        issue_text=issue_text,
    )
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
        fallback_results = index.search(query, top_k=candidate_k, domain=None)
        fallback_results = _post_process_results(
            results=fallback_results,
            top_k=top_k,
            query=query,
            intent_profile=intent_profile,
            issue_text=issue_text,
        )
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


def _post_process_results(
    *,
    results: list[SearchResult],
    top_k: int,
    query: str,
    intent_profile: IntentProfile,
    issue_text: str,
) -> list[SearchResult]:
    if not results:
        return []

    filtered = results
    if intent_profile.avoid_areas:
        issue_blob = issue_text.lower()
        non_avoided = [
            result
            for result in results
            if not _contains_avoided_area(result, intent_profile.avoid_areas, issue_blob)
        ]
        if non_avoided:
            filtered = non_avoided

    reranked: list[tuple[float, SearchResult]] = []
    for result in filtered:
        adjusted = result.score
        blob = _result_blob(result)
        area = result.chunk.product_area.lower()
        doc_title = f"{result.chunk.doc_id} {result.chunk.title}".lower()
        hint = intent_profile.product_area_hint.lower()

        if hint and any(part and part in area for part in hint.split("/")):
            adjusted *= 1.35
        if intent_profile.must_include_terms and any(
            term.lower() in doc_title or term.lower() in area for term in intent_profile.must_include_terms
        ):
            adjusted *= 1.25

        query_terms = {token for token in query.lower().split() if len(token) > 3}
        overlap = sum(1 for token in query_terms if token in blob)
        adjusted *= 1 + min(overlap, 6) * 0.03

        if "release-notes" in blob and not any(t in query.lower() for t in ("release", "new feature", "changelog")):
            adjusted *= 0.25
        if "greenhouse" in blob and not any(t in issue_text.lower() for t in ("greenhouse", "ats", "integration")):
            adjusted *= 0.20
        if "team-and-enterprise-plans" in blob and "bedrock" in query.lower():
            adjusted *= 0.20
        if any(marker in blob for marker in ("visual", "chart", "sports")) and not any(
            marker in issue_text.lower() for marker in ("visual", "chart", "sports")
        ):
            adjusted *= 0.25

        reranked.append((adjusted, result))

    reranked.sort(key=lambda item: item[0], reverse=True)
    return [
        SearchResult(chunk=result.chunk, score=float(adjusted), rank=rank)
        for rank, (adjusted, result) in enumerate(reranked[:top_k], 1)
    ]


def _contains_avoided_area(
    result: SearchResult,
    avoid_areas: tuple[str, ...],
    issue_blob: str,
) -> bool:
    blob = _result_blob(result)
    return any(area.lower() in blob and area.lower() not in issue_blob for area in avoid_areas)


def _result_blob(result: SearchResult) -> str:
    chunk = result.chunk
    return f"{chunk.product_area} {chunk.doc_id} {chunk.title} {chunk.text}".lower()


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
