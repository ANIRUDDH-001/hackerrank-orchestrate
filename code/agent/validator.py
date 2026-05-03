from __future__ import annotations

import re
from dataclasses import dataclass

from agent.answerability import ESCALATION_RESPONSE
from agent.intent import DEFAULT_PROFILE, IntentProfile
from agent.retriever import RetrievalResult

URL_RE = re.compile(r"https?://[^\s)]+")
PHONE_RE = re.compile(r"(?:\+?\d[\d\-\s().]{7,}\d)")


@dataclass
class ValidationResult:
    is_valid: bool
    reason: str


def validate_grounded_response(
    *,
    response_text: str,
    product_area: str,
    retrieval: RetrievalResult,
    min_score: float,
    intent_profile: IntentProfile = DEFAULT_PROFILE,
    issue_text: str = "",
) -> ValidationResult:
    """Validate that a reply is grounded in retrieved context."""
    if not response_text.strip():
        return ValidationResult(False, "Responder returned an empty response.")

    if not product_area.strip():
        return ValidationResult(False, "Responder returned an empty product area.")

    if not retrieval.results:
        return ValidationResult(False, "No retrieved evidence was available for the response.")

    if response_text.strip() == ESCALATION_RESPONSE:
        return ValidationResult(True, "Safe escalation response does not require grounding validation.")

    if retrieval.top_score < min_score:
        return ValidationResult(
            False,
            f"Retrieved evidence score {retrieval.top_score:.3f} is below the reply threshold.",
        )

    context_text = "\n".join(
        f"{result.chunk.doc_id}\n{result.chunk.text}" for result in retrieval.results[:3]
    )
    response_urls = set(URL_RE.findall(response_text))
    context_urls = set(URL_RE.findall(context_text))
    unsupported_urls = sorted(response_urls - context_urls)
    if unsupported_urls:
        return ValidationResult(
            False,
            f"Response introduced unsupported URL(s): {', '.join(unsupported_urls)}",
        )

    response_phones = set(_normalize_phone(phone) for phone in PHONE_RE.findall(response_text))
    context_phones = set(_normalize_phone(phone) for phone in PHONE_RE.findall(context_text))
    unsupported_phones = sorted(phone for phone in response_phones if phone and phone not in context_phones)
    if unsupported_phones:
        return ValidationResult(
            False,
            "Response introduced unsupported phone number(s).",
        )

    relevance = _validate_intent_relevance(
        response_text=response_text,
        product_area=product_area,
        intent_profile=intent_profile,
        issue_text=issue_text,
    )
    if not relevance.is_valid:
        return relevance

    return ValidationResult(True, "Response passed grounding validation.")


def _normalize_phone(value: str) -> str:
    return re.sub(r"\D", "", value)


def _validate_intent_relevance(
    *,
    response_text: str,
    product_area: str,
    intent_profile: IntentProfile,
    issue_text: str,
) -> ValidationResult:
    response = response_text.lower()
    area = product_area.lower()
    issue = issue_text.lower()

    artifacts = (
        "release notes",
        "greenhouse",
        "google calendar",
        "sports",
        "chart",
        "public link",
        "test health",
        "📄",
        "\\ ",
    )
    for artifact in artifacts:
        if artifact in response and artifact not in issue:
            return ValidationResult(False, f"Response contains unrelated artifact: {artifact}.")

    if intent_profile is DEFAULT_PROFILE or not intent_profile.has_constraints:
        return ValidationResult(True, "No intent-specific response validation applied.")

    for avoided in intent_profile.avoid_areas:
        avoided_l = avoided.lower()
        if avoided_l in response and avoided_l not in issue:
            return ValidationResult(False, f"Response contains avoided area for intent: {avoided}.")
        if avoided_l in area and avoided_l not in issue:
            return ValidationResult(False, f"Product area conflicts with intent: {avoided}.")

    terms = intent_profile.response_terms or intent_profile.must_include_terms
    if terms and not any(term.lower() in response for term in terms):
        return ValidationResult(
            False,
            "Response does not contain required intent term(s): " + ", ".join(terms),
        )

    return ValidationResult(True, "Response matches intent relevance checks.")
