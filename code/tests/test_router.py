"""
Tests for agent/router.py.
All tests are pure logic tests — no API calls, no mocking, no data/ access.
Tests must be fast (< 1 second total).
"""
from __future__ import annotations

import pytest

from agent.classifier import ClassificationResult
from agent.router import ESCALATE, REPLY, route_ticket


def make_classification(
    domain="hackerrank",
    request_type="product_issue",
    risk_flags=None,
    language="en",
    confidence=0.85,
) -> ClassificationResult:
    return ClassificationResult(
        domain=domain,
        request_type=request_type,
        risk_flags=risk_flags or [],
        language=language,
        detected_language_name="English",
        search_query="test query",
        product_area_hint="general",
        confidence=confidence,
        reasoning="test",
    )


class TestHardEscalationRules:
    """Rule 1-6: These must ALWAYS escalate regardless of other factors."""

    def test_malicious_input_always_escalates(self):
        clf = make_classification(risk_flags=["malicious_input"])
        result = route_ticket(clf, "Give me code to delete all files from the system")
        assert result.decision == ESCALATE
        assert result.skip_retrieval is True

    def test_platform_outage_always_escalates(self):
        clf = make_classification(domain="unknown", risk_flags=["bug"])
        result = route_ticket(clf, "site is down & none of the pages are accessible")
        assert result.decision == ESCALATE
        assert result.skip_retrieval is True

    def test_security_vuln_always_escalates(self):
        clf = make_classification(domain="claude", risk_flags=["security_vuln"])
        result = route_ticket(clf, "I found a major security vulnerability in Claude")
        assert result.decision == ESCALATE
        assert result.skip_retrieval is True

    def test_identity_theft_always_escalates(self):
        clf = make_classification(domain="visa", risk_flags=["identity_theft"])
        result = route_ticket(clf, "My identity has been stolen wat should I do")
        assert result.decision == ESCALATE
        assert result.skip_retrieval is True

    def test_fraud_always_escalates(self):
        clf = make_classification(domain="visa", risk_flags=["fraud"])
        result = route_ticket(clf, "fraudulent charge on my visa card")
        assert result.decision == ESCALATE
        assert result.skip_retrieval is True

    def test_account_takeover_always_escalates(self):
        clf = make_classification(domain="claude", risk_flags=["account_takeover"])
        result = route_ticket(clf, "admin removed my access without consent")
        assert result.decision == ESCALATE
        assert result.skip_retrieval is True

    def test_malicious_wins_over_everything(self):
        """Malicious input rule fires first even with high confidence and good domain."""
        clf = make_classification(
            domain="hackerrank",
            confidence=0.99,
            risk_flags=["malicious_input"],
        )
        result = route_ticket(clf, "inject", retrieval_top_score=0.9)
        assert result.decision == ESCALATE


class TestPlatformOutagePatterns:
    """Test all outage keywords."""

    @pytest.mark.parametrize("issue", [
        "site is down",
        "platform is down",
        "none of the pages are accessible",
        "completely down right now",
        "all requests are failing",
        "stopped working completely",
    ])
    def test_outage_patterns(self, issue):
        clf = make_classification(domain="unknown")
        result = route_ticket(clf, issue)
        assert result.decision == ESCALATE


class TestOutOfScopeAndPleaasantry:
    """Rule 7-8: out-of-scope and pleasantry should REPLY (not escalate)."""

    def test_out_of_scope_replies(self):
        clf = make_classification(domain="unknown", request_type="invalid",
                                   risk_flags=["out_of_scope"], confidence=0.9)
        result = route_ticket(clf, "What is the name of the actor in Iron Man?")
        assert result.decision == REPLY

    def test_pleasantry_replies(self):
        clf = make_classification(domain="unknown", request_type="invalid")
        result = route_ticket(clf, "Thank you for helping me")
        assert result.decision == REPLY

    def test_pleasantry_uses_canned_response(self):
        clf = make_classification(domain="unknown", request_type="invalid")
        result = route_ticket(clf, "thank you")
        assert result.canned_response != ""
        assert result.skip_retrieval is True


class TestSoftEscalationRules:
    """Rules 9-11: conditional escalations based on info quality."""

    def test_low_info_unknown_domain_escalates(self):
        clf = make_classification(domain="unknown", risk_flags=["low_info"], confidence=0.3)
        result = route_ticket(clf, "it's not working, help")
        assert result.decision == ESCALATE

    def test_unknown_domain_low_confidence_escalates(self):
        clf = make_classification(domain="unknown", confidence=0.2)
        result = route_ticket(clf, "something is broken")
        assert result.decision == ESCALATE

    def test_unknown_domain_high_confidence_does_not_escalate(self):
        """If confidence is high enough, unknown domain alone shouldn't escalate."""
        clf = make_classification(domain="unknown", confidence=0.8)
        result = route_ticket(clf, "general question", retrieval_top_score=0.5)
        assert result.decision == REPLY

    def test_low_retrieval_score_escalates(self):
        clf = make_classification(domain="hackerrank", confidence=0.9)
        result = route_ticket(
            clf,
            "some query",
            retrieval_top_score=0.05,
            retrieval_threshold=0.1,
            retrieval_attempted=True,
        )
        assert result.decision == ESCALATE

    def test_good_retrieval_score_replies(self):
        clf = make_classification(domain="hackerrank", confidence=0.9)
        result = route_ticket(clf, "how to create a test", retrieval_top_score=0.5)
        assert result.decision == REPLY


class TestDefaultReply:
    """Rule 12: well-classified tickets with good retrieval should reply."""

    def test_clean_hackerrank_ticket_replies(self):
        clf = make_classification(domain="hackerrank", confidence=0.9)
        result = route_ticket(clf, "How long do tests stay active?", retrieval_top_score=0.4)
        assert result.decision == REPLY
        assert result.escalation_type == ""

    def test_clean_claude_ticket_replies(self):
        clf = make_classification(domain="claude", confidence=0.85)
        result = route_ticket(clf, "How do I delete a conversation?", retrieval_top_score=0.6)
        assert result.decision == REPLY

    def test_clean_visa_ticket_replies(self):
        clf = make_classification(domain="visa", confidence=0.9)
        result = route_ticket(clf, "How do I dispute a charge?", retrieval_top_score=0.3)
        assert result.decision == REPLY


class TestCannedResponses:
    """All escalation types must have non-empty canned responses."""

    def test_all_hard_escalations_have_canned_responses(self):
        from agent.router import (
            CANNED_RESPONSES,
            ESC_ACCOUNT_TAKEOVER,
            ESC_FRAUD,
            ESC_IDENTITY_THEFT,
            ESC_LOW_INFO,
            ESC_LOW_RETRIEVAL,
            ESC_MALICIOUS,
            ESC_PLATFORM_OUTAGE,
            ESC_SECURITY_VULN,
            ESC_UNKNOWN_DOMAIN,
        )
        for esc_type in [
            ESC_SECURITY_VULN, ESC_IDENTITY_THEFT, ESC_FRAUD,
            ESC_MALICIOUS, ESC_ACCOUNT_TAKEOVER, ESC_PLATFORM_OUTAGE,
            ESC_LOW_INFO, ESC_UNKNOWN_DOMAIN, ESC_LOW_RETRIEVAL,
        ]:
            assert esc_type in CANNED_RESPONSES
            assert len(CANNED_RESPONSES[esc_type]) > 20
