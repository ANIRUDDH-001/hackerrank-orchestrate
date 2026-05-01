from __future__ import annotations

import re
from dataclasses import dataclass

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
) -> ValidationResult:
    """Validate that a reply is grounded in retrieved context."""
    if not response_text.strip():
        return ValidationResult(False, "Responder returned an empty response.")

    if not product_area.strip():
        return ValidationResult(False, "Responder returned an empty product area.")

    if not retrieval.results:
        return ValidationResult(False, "No retrieved evidence was available for the response.")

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

    return ValidationResult(True, "Response passed grounding validation.")


def _normalize_phone(value: str) -> str:
    return re.sub(r"\D", "", value)
