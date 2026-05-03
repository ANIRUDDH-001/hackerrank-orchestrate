from __future__ import annotations

from agent.answerability import assess_answerability
from agent.classifier import ClassificationResult
from agent.intent import normalize_ticket_intent
from agent.retriever import RetrievalResult
from corpus.chunker import Chunk
from corpus.index import SearchResult


def make_classification(domain: str) -> ClassificationResult:
    return ClassificationResult(
        domain=domain,
        request_type="product_issue",
        risk_flags=[],
        language="en",
        detected_language_name="English",
        search_query="original query",
        product_area_hint="general",
        confidence=0.9,
        reasoning="test",
    )


def make_retrieval(product_area: str, title: str, text: str) -> RetrievalResult:
    chunk = Chunk(
        chunk_id="doc__chunk_0",
        doc_id=f"{product_area}/doc.md",
        domain="hackerrank",
        product_area=product_area,
        title=title,
        text=text,
        source_ref=f"{title} ({product_area})",
    )
    result = SearchResult(chunk=chunk, score=1.0, rank=1)
    return RetrievalResult([result], 1.0, "hackerrank", False, "query")


def test_normalizes_payment_refund_intent():
    clf = make_classification("hackerrank")
    profile = normalize_ticket_intent(
        clf,
        issue="I had an issue with my payment with order ID cs_live_123. Give me my money.",
        subject="Give me my money",
    )
    assert profile.canonical_intent == "hackerrank_billing_payment_refund"
    assert clf.search_query == "hackerrank subscription payment billing refund"
    assert clf.product_area_hint == "billing"


def test_normalizes_known_bad_intents():
    cases = [
        ("hackerrank", "i can not able to see apply tab", "hackerrank_apply_tab_job_application"),
        ("hackerrank", "compatibility check failed due to zoom connectivity", "hackerrank_compatibility_zoom_check"),
        ("hackerrank", "please reschedule my assessment", "hackerrank_assessment_reschedule"),
        ("hackerrank", "candidate sent back to HR lobby after inactivity timeout", "hackerrank_candidate_interviewer_inactivity_timeout"),
        ("hackerrank", "remove an interviewer from the platform", "hackerrank_remove_user_interviewer"),
        ("claude", "how long will my data be used to improve the models", "claude_model_improvement_data_retention"),
        ("claude", "all requests to claude with aws bedrock are failing", "claude_amazon_bedrock_requests_failing"),
        ("claude", "professor setup claude lti key for students", "claude_lti_students_education"),
    ]
    for domain, issue, expected in cases:
        clf = make_classification(domain)
        profile = normalize_ticket_intent(clf, issue=issue, subject="")
        assert profile.canonical_intent == expected


def test_answerability_rejects_greenhouse_for_payment():
    clf = make_classification("hackerrank")
    profile = normalize_ticket_intent(clf, issue="payment order refund", subject="")
    retrieval = make_retrieval(
        "applicant-tracking-systems/greenhouse",
        "Greenhouse Integration",
        "Greenhouse payment integration public link",
    )
    result = assess_answerability(
        intent_profile=profile,
        retrieval=retrieval,
        issue_text="payment order refund",
    )
    assert result.is_answerable is False


def test_answerability_rejects_release_notes_for_timeout():
    clf = make_classification("hackerrank")
    profile = normalize_ticket_intent(clf, issue="candidate inactivity timeout lobby", subject="")
    retrieval = make_retrieval(
        "general-help/release-notes",
        "January Release Notes",
        "January 2026 Release Notes Screen Skills Platform",
    )
    result = assess_answerability(intent_profile=profile, retrieval=retrieval, issue_text="candidate inactivity timeout lobby")
    assert result.is_answerable is False


def test_answerability_accepts_correct_billing_evidence():
    clf = make_classification("hackerrank")
    profile = normalize_ticket_intent(clf, issue="payment order refund", subject="")
    retrieval = make_retrieval(
        "settings/user-account-settings-and-preferences",
        "Manage subscriptions",
        "Subscription billing payment refund support can help with charge issues.",
    )
    result = assess_answerability(intent_profile=profile, retrieval=retrieval, issue_text="payment order refund")
    assert result.is_answerable is True
