from __future__ import annotations

import re
from dataclasses import dataclass

from agent.intent import DEFAULT_PROFILE, IntentProfile
from agent.retriever import RetrievalResult


ESCALATION_RESPONSE = (
    "We could not find support documentation specific enough to answer this accurately. "
    "A human support agent should review this request rather than risk giving incorrect guidance."
)


@dataclass(frozen=True)
class AnswerabilityResult:
    is_answerable: bool
    reason: str


def assess_answerability(
    *,
    intent_profile: IntentProfile,
    retrieval: RetrievalResult,
    issue_text: str,
) -> AnswerabilityResult:
    if not retrieval.results:
        return AnswerabilityResult(False, "No support documentation was retrieved.")

    if intent_profile is DEFAULT_PROFILE or not intent_profile.has_constraints:
        return _generic_answerability(retrieval=retrieval, issue_text=issue_text)

    top = retrieval.results[0].chunk
    top_blob = _blob(top.product_area, top.doc_id, top.title, top.text)
    combined = _blob(*(result.chunk.text for result in retrieval.results[:3]))
    issue_blob = issue_text.lower()

    blocked = [
        area
        for area in intent_profile.avoid_areas
        if area.lower() in top_blob and area.lower() not in issue_blob
    ]
    if blocked:
        return AnswerabilityResult(
            False,
            f"Top source conflicts with canonical intent; avoided area matched: {', '.join(blocked)}.",
        )

    if intent_profile.must_include_terms and not _contains_any(
        combined,
        intent_profile.must_include_terms,
    ):
        return AnswerabilityResult(
            False,
            "Retrieved evidence did not contain required terms for "
            f"{intent_profile.canonical_intent}: {', '.join(intent_profile.must_include_terms)}.",
        )

    if intent_profile.force_escalate_if_no_exact_evidence:
        area_hint = intent_profile.product_area_hint.lower()
        query_terms = _important_terms(intent_profile.search_query)
        title_area_doc = _blob(top.product_area, top.doc_id, top.title)
        has_area_match = any(part and part in title_area_doc for part in area_hint.split("/"))
        has_term_match = len(query_terms & set(re.findall(r"[a-z0-9]+", top_blob))) >= 2
        if not has_area_match and not has_term_match:
            return AnswerabilityResult(
                False,
                "Top source did not match the normalized intent area or enough canonical query terms.",
            )

    return AnswerabilityResult(True, "Retrieved evidence is compatible with the normalized intent.")


def _generic_answerability(*, retrieval: RetrievalResult, issue_text: str) -> AnswerabilityResult:
    top = retrieval.results[0].chunk
    blob = _blob(top.product_area, top.doc_id, top.title, top.text)
    issue = issue_text.lower()
    generic_bad = (
        "release notes",
        "greenhouse",
        "google calendar",
        "sports",
        "chart",
        "test health",
        "public link",
    )
    for marker in generic_bad:
        if marker in blob and marker not in issue:
            return AnswerabilityResult(
                False,
                f"Top source appears unrelated or too generic for the ticket: {marker}.",
            )
    return AnswerabilityResult(True, "No intent-specific answerability constraints applied.")


def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term.lower() in text for term in terms)


def _important_terms(query: str) -> set[str]:
    stop = {"the", "and", "for", "with", "support", "hackerrank", "claude", "visa"}
    return {term for term in re.findall(r"[a-z0-9]+", query.lower()) if len(term) > 2 and term not in stop}


def _blob(*parts: str) -> str:
    return " ".join(part or "" for part in parts).lower()
