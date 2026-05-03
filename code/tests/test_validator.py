from __future__ import annotations

from agent.answerability import ESCALATION_RESPONSE
from agent.intent import IntentProfile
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


def test_validator_rejects_unrelated_artifact():
    retrieval = make_retrieval("Billing payment refund support article.")
    validation = validate_grounded_response(
        response_text="Greenhouse Integration Guide explains Public Link settings.",
        product_area="billing",
        retrieval=retrieval,
        min_score=0.1,
        issue_text="payment refund",
    )
    assert validation.is_valid is False
    assert "artifact" in validation.reason


def test_validator_rejects_product_area_mismatch_for_intent():
    retrieval = make_retrieval("Subscription billing payment refund support article.")
    intent = IntentProfile(
        canonical_intent="hackerrank_billing_payment_refund",
        search_query="hackerrank subscription payment billing refund",
        product_area_hint="billing",
        response_terms=("billing", "payment", "refund"),
        avoid_areas=("greenhouse",),
        force_escalate_if_no_exact_evidence=True,
    )
    validation = validate_grounded_response(
        response_text="Use Greenhouse to configure public link settings.",
        product_area="applicant-tracking-systems/greenhouse",
        retrieval=retrieval,
        min_score=0.1,
        intent_profile=intent,
        issue_text="payment refund",
    )
    assert validation.is_valid is False


def test_validator_allows_safe_escalation_text():
    retrieval = make_retrieval("Some weak evidence.")
    validation = validate_grounded_response(
        response_text=ESCALATION_RESPONSE,
        product_area="unknown",
        retrieval=retrieval,
        min_score=0.1,
    )
    assert validation.is_valid is True


def test_validator_allows_good_visa_minimum_spend_response():
    retrieval = make_retrieval(
        "If a merchant requires the purchase amount on a credit card is greater than US$10, "
        "notify your Visa card issuer."
    )
    validation = validate_grounded_response(
        response_text="If a merchant requires a Visa credit card purchase amount greater than US$10, notify your Visa card issuer.",
        product_area="visa",
        retrieval=retrieval,
        min_score=0.1,
        issue_text="merchant minimum 10 on Visa card",
    )
    assert validation.is_valid is True


def test_validator_allows_good_certificate_name_response():
    retrieval = make_retrieval(
        "You can update the name on your certificate only once per account."
    )
    validation = validate_grounded_response(
        response_text="You can update the name on your certificate only once per account.",
        product_area="community/certifications",
        retrieval=retrieval,
        min_score=0.1,
        issue_text="certificate name update",
    )
    assert validation.is_valid is True
