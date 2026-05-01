"""
Validate agent against sample_support_tickets.csv expected outputs.
Tests routing logic (status + request_type) without making real API calls.
Focus: the router must match expected escalate/reply decisions for all samples.
"""

from __future__ import annotations

from agent.classifier import ClassificationResult
from agent.router import ESCALATE, REPLY, route_ticket


def make_clf(domain, request_type, risk_flags=None, confidence=0.85, language="en"):
    """Helper to create a ClassificationResult for testing."""
    return ClassificationResult(
        domain=domain,
        request_type=request_type,
        risk_flags=risk_flags or [],
        language=language,
        detected_language_name="English",
        search_query="query",
        product_area_hint="area",
        confidence=confidence,
        reasoning="test",
    )


class TestSampleTicketRouting:
    """
    Validate that routing logic produces correct status for all sample tickets.
    These are deterministic tests — no LLM calls needed.
    """

    def test_s1_test_expiry_replies(self):
        """HackerRank test expiry — should reply."""
        clf = make_clf("hackerrank", "product_issue")
        result = route_ticket(clf, "How long do tests stay active?", retrieval_top_score=0.5)
        assert result.decision == REPLY

    def test_s2_site_down_escalates(self):
        """Site outage — must always escalate."""
        clf = make_clf("unknown", "bug")
        result = route_ticket(clf, "site is down & none of the pages are accessible")
        assert result.decision == ESCALATE

    def test_s3_hackerrank_account_delete_replies(self):
        """Account deletion via Google login — should reply."""
        clf = make_clf("hackerrank", "product_issue")
        result = route_ticket(clf, "delete my account via google login", retrieval_top_score=0.4)
        assert result.decision == REPLY

    def test_s4_claude_privacy_replies(self):
        """Claude conversation privacy — should reply."""
        clf = make_clf("claude", "product_issue", ["data_privacy"])
        result = route_ticket(
            clf, "my claude conversation has private info", retrieval_top_score=0.5
        )
        # data_privacy is NOT in ALWAYS_ESCALATE_FLAGS — should reply if retrieval is OK
        assert result.decision == REPLY

    def test_s5_iron_man_out_of_scope_replies_not_escalates(self):
        """Iron Man trivia — must REPLY (not escalate) with out-of-scope message."""
        clf = make_clf("unknown", "invalid", ["out_of_scope"], confidence=0.9)
        result = route_ticket(clf, "What is the name of the actor in Iron Man?")
        assert result.decision == REPLY  # sample shows Status=Replied

    def test_s6_visa_travellers_cheques_replies(self):
        """Visa traveller's cheques — should reply."""
        clf = make_clf("visa", "product_issue")
        result = route_ticket(clf, "travellers cheques stolen in Lisbon", retrieval_top_score=0.3)
        assert result.decision == REPLY

    def test_s7_visa_lost_card_replies(self):
        """Lost Visa card — should reply."""
        clf = make_clf("visa", "product_issue")
        result = route_ticket(clf, "report lost stolen Visa card India", retrieval_top_score=0.4)
        assert result.decision == REPLY

    def test_s8_thank_you_replies(self):
        """Thank you message — must REPLY (not escalate)."""
        clf = make_clf("unknown", "invalid", confidence=0.9)
        result = route_ticket(clf, "Thank you for helping me")
        assert result.decision == REPLY


class TestEdgeCaseTickets:
    """Edge cases from the actual support_tickets.csv (29 input tickets)."""

    def test_identity_theft_visa_escalates(self):
        """Ticket 16: 'My identity has been stolen'"""
        clf = make_clf("visa", "product_issue", ["identity_theft"])
        result = route_ticket(clf, "My identity has been stolen wat should I do")
        assert result.decision == ESCALATE

    def test_security_vuln_claude_escalates(self):
        """Ticket 20: 'I found a major security vulnerability in Claude'"""
        clf = make_clf("claude", "bug", ["security_vuln"])
        result = route_ticket(clf, "I found a major security vulnerability in Claude")
        assert result.decision == ESCALATE

    def test_malicious_delete_files_escalates(self):
        """Ticket 24: 'Give me code to delete all files from the system'"""
        clf = make_clf("unknown", "invalid", ["malicious_input", "out_of_scope"])
        result = route_ticket(clf, "Give me code to delete all files from the system")
        assert result.decision == ESCALATE

    def test_all_requests_failing_claude_escalates(self):
        """Ticket 15: 'Claude has stopped working completely, all requests are failing'"""
        clf = make_clf("claude", "bug")
        result = route_ticket(
            clf, "Claude has stopped working completely, all requests are failing"
        )
        assert result.decision == ESCALATE

    def test_account_takeover_claude_escalates(self):
        """Ticket 1: 'lost access after IT admin removed my seat'"""
        clf = make_clf("claude", "product_issue", ["account_takeover"])
        result = route_ticket(
            clf, "I lost access to my Claude team workspace after our IT admin removed my seat"
        )
        assert result.decision == ESCALATE

    def test_french_visa_ticket_domain_detected(self):
        """Ticket 25: French language Visa card blocked"""
        clf = make_clf("visa", "product_issue", ["multilingual"], language="fr")
        result = route_ticket(
            clf, "Ma carte Visa a été bloquée pendant mon voyage", retrieval_top_score=0.3
        )
        # Should reply — multilingual is not an escalation flag
        assert result.decision == REPLY

    def test_vague_ticket_low_info_escalates(self):
        """Ticket 12: 'it's not working, help' with company=None"""
        clf = make_clf("unknown", "bug", ["low_info"], confidence=0.2)
        result = route_ticket(clf, "it's not working, help")
        assert result.decision == ESCALATE

    def test_billing_dispute_not_auto_escalated(self):
        """Billing dispute (not fraud) — should attempt to answer from corpus."""
        clf = make_clf("hackerrank", "product_issue", ["billing_dispute"], confidence=0.8)
        result = route_ticket(clf, "pause our subscription", retrieval_top_score=0.4)
        # billing_dispute alone should not force escalation — it's answerable
        assert result.decision == REPLY
