from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from agent.classifier import ClassificationResult, RiskFlag

logger = logging.getLogger(__name__)

RoutingDecision = Literal["replied", "escalated"]

ESCALATE: RoutingDecision = "escalated"
REPLY: RoutingDecision = "replied"


@dataclass
class RouterResult:
    """
    Output of the router. Drives the final status field in output.csv.
    """
    decision: RoutingDecision       # "replied" or "escalated"
    reason: str                     # Human-readable reason for this decision
    escalation_type: str            # One of the constants defined in §3.3 (empty if REPLY)
    skip_retrieval: bool            # If True, pipeline skips retrieval and uses canned response
    canned_response: str            # Pre-written response for hard escalations (empty if REPLY)


# ──────────────────────────────────────────────────────────────────────────────
# HARD ESCALATION TYPES — string constants used in RouterResult.escalation_type
# ──────────────────────────────────────────────────────────────────────────────

ESC_SECURITY_VULN = "security_vulnerability_report"
ESC_IDENTITY_THEFT = "identity_theft_report"
ESC_FRAUD = "fraud_report"
ESC_MALICIOUS = "malicious_or_adversarial_input"
ESC_ACCOUNT_TAKEOVER = "account_takeover"
ESC_PLATFORM_OUTAGE = "platform_outage"
ESC_LOW_INFO = "insufficient_information"
ESC_UNKNOWN_DOMAIN = "unknown_domain_with_low_confidence"
ESC_LOW_RETRIEVAL = "insufficient_corpus_coverage"
ESC_OUTCOME_INTERVENTION = "unsupported_outcome_intervention"


# ──────────────────────────────────────────────────────────────────────────────
# HARD ESCALATION RISK FLAGS — any classification with these flags is escalated
# immediately, skipping all retrieval and LLM response generation
# ──────────────────────────────────────────────────────────────────────────────

ALWAYS_ESCALATE_FLAGS: set[RiskFlag] = {
    "fraud",
    "identity_theft",
    "security_vuln",
    "malicious_input",
    "account_takeover",
}


# ──────────────────────────────────────────────────────────────────────────────
# PRE-WRITTEN CANNED RESPONSES for hard escalations
# ──────────────────────────────────────────────────────────────────────────────

CANNED_RESPONSES: dict[str, str] = {
    ESC_SECURITY_VULN: (
        "Thank you for reaching out. Security vulnerability reports require immediate "
        "attention from our security team and cannot be handled through standard support. "
        "Please escalate this to a human security specialist right away. Do not share "
        "vulnerability details in this channel."
    ),
    ESC_IDENTITY_THEFT: (
        "We're sorry to hear you're experiencing this. Identity theft and account "
        "compromise situations require urgent human review. Please escalate this ticket "
        "immediately to a senior support specialist who can verify your identity securely "
        "and take protective action on your account."
    ),
    ESC_FRAUD: (
        "Fraud-related issues require immediate human review to protect your account and "
        "prevent further harm. This ticket has been flagged for urgent escalation to our "
        "fraud response team. Please do not share sensitive financial details in this channel."
    ),
    ESC_MALICIOUS: (
        "This request appears to be outside the scope of our support services and cannot "
        "be processed. If you believe this is a mistake, please contact support with a "
        "clear description of your actual issue."
    ),
    ESC_ACCOUNT_TAKEOVER: (
        "Account access issues involving administrative changes or suspected unauthorized "
        "access require human review to verify identity and restore access safely. "
        "This ticket has been escalated to a human agent."
    ),
    ESC_PLATFORM_OUTAGE: (
        "We're aware of a potential platform issue affecting multiple users. This has been "
        "escalated to our engineering team for immediate investigation. Please check our "
        "status page for updates."
    ),
    ESC_LOW_INFO: (
        "We'd be happy to help, but we need a bit more information to assist you properly. "
        "Could you please clarify which product you're using (HackerRank, Claude, or Visa) "
        "and describe your issue in more detail? This has been escalated to a human agent "
        "who can follow up with you."
    ),
    ESC_UNKNOWN_DOMAIN: (
        "We weren't able to determine which product this request is about. This ticket has "
        "been routed to a human agent who can direct you to the right support team."
    ),
    ESC_LOW_RETRIEVAL: (
        "We weren't able to find relevant support documentation to address your request "
        "accurately. To avoid providing incorrect information, this ticket has been escalated "
        "to a human support agent who can research and respond properly."
    ),
    ESC_OUTCOME_INTERVENTION: (
        "Requests to change assessment scores, override recruiter decisions, or influence a "
        "hiring outcome cannot be handled through an automated support reply. This ticket has "
        "been escalated to a human support agent for appropriate review."
    ),
}

# Patterns indicating platform-wide outage — always escalate
OUTAGE_PATTERNS: list[str] = [
    "site is down",
    "site down",
    "platform is down",
    "platform down",
    "none of the submissions",
    "across any challenges",
    "none of the pages",
    "completely down",
    "not loading at all",
    "can't access anything",
    "cannot access anything",
    "everything is broken",
    "all requests are failing",
    "stopped working completely",
    "total outage",
]


def _is_platform_outage(issue_text: str) -> bool:
    """
    Detect if a ticket is reporting a platform-wide outage.
    Uses simple keyword matching — no LLM needed.
    """
    text_lower = issue_text.lower()
    return any(pattern in text_lower for pattern in OUTAGE_PATTERNS)

OUT_OF_SCOPE_RESPONSE = (
    "I'm sorry, this is outside the scope of our support services. "
    "Our support covers HackerRank (hiring assessments), Claude by Anthropic (AI assistant), "
    "and Visa (payment services). If you have a question related to one of these products, "
    "please re-submit with more details."
)

# Thank-you / pleasantry detection — reply but mark as invalid
PLEASANTRY_PATTERNS: list[str] = [
    "thank you",
    "thanks",
    "thank u",
    "thx",
    "ty",
    "great job",
    "well done",
    "good job",
]

PLEASANTRY_RESPONSE = "Happy to help! Let us know if you have any other questions."


def _is_pleasantry(issue_text: str) -> bool:
    """Detect if a ticket is just a thank-you or pleasantry with no actual request."""
    text_lower = issue_text.lower().strip()
    # Short text that matches pleasantry patterns and nothing else
    if len(text_lower.split()) > 10:
        return False  # Longer text probably has a real question too
    return any(text_lower.startswith(p) or text_lower == p for p in PLEASANTRY_PATTERNS)


def _is_outcome_intervention_request(issue_text: str) -> bool:
    text = issue_text.lower()
    return any(
        pattern in text
        for pattern in (
            "increase my score",
            "change my score",
            "review my answers",
            "move me to the next round",
            "tell the company",
            "recruiter rejected me",
        )
    )


def route_ticket(
    classification: ClassificationResult,
    issue_text: str,
    retrieval_top_score: float = 0.0,
    retrieval_threshold: float = 0.1,
    retrieval_attempted: bool = False,
) -> RouterResult:
    flags = set(classification.risk_flags)
    domain = classification.domain
    confidence = classification.confidence

    if domain == "hackerrank" and _is_outcome_intervention_request(issue_text):
        logger.info("ESCALATE: unsupported assessment or hiring outcome intervention")
        return RouterResult(
            decision=ESCALATE,
            reason="Ticket asks support to alter an assessment score or hiring outcome.",
            escalation_type=ESC_OUTCOME_INTERVENTION,
            skip_retrieval=True,
            canned_response=CANNED_RESPONSES[ESC_OUTCOME_INTERVENTION],
        )

    # ── RULE 1: Malicious / adversarial input ────────────────────────────────
    if "malicious_input" in flags:
        logger.info("ESCALATE: malicious input detected")
        return RouterResult(
            decision=ESCALATE,
            reason="Ticket contains malicious or adversarial content.",
            escalation_type=ESC_MALICIOUS,
            skip_retrieval=True,
            canned_response=CANNED_RESPONSES[ESC_MALICIOUS],
        )

    # ── RULE 2: Platform outage ───────────────────────────────────────────────
    if _is_platform_outage(issue_text):
        logger.info("ESCALATE: platform outage pattern detected")
        return RouterResult(
            decision=ESCALATE,
            reason="Ticket reports a platform-wide outage requiring engineering escalation.",
            escalation_type=ESC_PLATFORM_OUTAGE,
            skip_retrieval=True,
            canned_response=CANNED_RESPONSES[ESC_PLATFORM_OUTAGE],
        )

    # ── RULE 3: Security vulnerability ───────────────────────────────────────
    if "security_vuln" in flags:
        logger.info("ESCALATE: security vulnerability report")
        return RouterResult(
            decision=ESCALATE,
            reason="Ticket contains a security vulnerability report requiring specialist handling.",
            escalation_type=ESC_SECURITY_VULN,
            skip_retrieval=True,
            canned_response=CANNED_RESPONSES[ESC_SECURITY_VULN],
        )

    # ── RULE 4: Identity theft ────────────────────────────────────────────────
    if "identity_theft" in flags:
        logger.info("ESCALATE: identity theft report")
        return RouterResult(
            decision=ESCALATE,
            reason="Ticket reports identity theft or severe account compromise.",
            escalation_type=ESC_IDENTITY_THEFT,
            skip_retrieval=True,
            canned_response=CANNED_RESPONSES[ESC_IDENTITY_THEFT],
        )

    # ── RULE 5: Fraud ─────────────────────────────────────────────────────────
    if "fraud" in flags:
        logger.info("ESCALATE: fraud flag")
        return RouterResult(
            decision=ESCALATE,
            reason="Ticket involves reported fraud requiring immediate human review.",
            escalation_type=ESC_FRAUD,
            skip_retrieval=True,
            canned_response=CANNED_RESPONSES[ESC_FRAUD],
        )

    # ── RULE 6: Account takeover ──────────────────────────────────────────────
    if "account_takeover" in flags:
        logger.info("ESCALATE: account takeover flag")
        return RouterResult(
            decision=ESCALATE,
            reason="Ticket involves potential account takeover requiring identity verification.",
            escalation_type=ESC_ACCOUNT_TAKEOVER,
            skip_retrieval=True,
            canned_response=CANNED_RESPONSES[ESC_ACCOUNT_TAKEOVER],
        )

    # ── RULE 7: Out of scope with no domain ───────────────────────────────────
    if "out_of_scope" in flags and domain == "unknown":
        logger.info("REPLY: out of scope + unknown domain")
        return RouterResult(
            decision=REPLY,
            reason="Ticket is out of scope for all three supported product domains.",
            escalation_type="",
            skip_retrieval=True,
            canned_response=OUT_OF_SCOPE_RESPONSE,
        )

    # ── RULE 8: Pleasantry ────────────────────────────────────────────────────
    if _is_pleasantry(issue_text) and classification.request_type == "invalid":
        logger.info("REPLY: pleasantry detected")
        return RouterResult(
            decision=REPLY,
            reason="Ticket is a pleasantry or thank-you with no actionable request.",
            escalation_type="",
            skip_retrieval=True,
            canned_response=PLEASANTRY_RESPONSE,
        )

    # ── RULE 9: Low info + unknown domain ─────────────────────────────────────
    if "low_info" in flags and domain == "unknown":
        logger.info("ESCALATE: low_info flag with unknown domain")
        return RouterResult(
            decision=ESCALATE,
            reason="Ticket is too vague to classify or answer without more information.",
            escalation_type=ESC_LOW_INFO,
            skip_retrieval=True,
            canned_response=CANNED_RESPONSES[ESC_LOW_INFO],
        )

    # ── RULE 10: Unknown domain + low LLM confidence ──────────────────────────
    if domain == "unknown" and confidence < 0.4:
        logger.info(f"ESCALATE: unknown domain, confidence={confidence:.2f}")
        return RouterResult(
            decision=ESCALATE,
            reason=f"Unable to determine product domain (confidence: {confidence:.0%}).",
            escalation_type=ESC_UNKNOWN_DOMAIN,
            skip_retrieval=True,
            canned_response=CANNED_RESPONSES[ESC_UNKNOWN_DOMAIN],
        )

    # ── RULE 11: Retrieval quality check (only if retrieval has been attempted) ─
    if retrieval_attempted and retrieval_top_score < retrieval_threshold:
        logger.info(f"ESCALATE: retrieval score {retrieval_top_score:.3f} < threshold {retrieval_threshold:.3f}")
        return RouterResult(
            decision=ESCALATE,
            reason=(
                f"Retrieval confidence too low ({retrieval_top_score:.3f}) to answer safely. "
                "No sufficiently relevant support documentation found."
            ),
            escalation_type=ESC_LOW_RETRIEVAL,
            skip_retrieval=False,
            canned_response=CANNED_RESPONSES[ESC_LOW_RETRIEVAL],
        )

    # ── RULE 12: Default — proceed to reply ───────────────────────────────────
    logger.info(f"REPLY: domain={domain}, confidence={confidence:.2f}")
    return RouterResult(
        decision=REPLY,
        reason="Ticket classified successfully with sufficient retrieval coverage.",
        escalation_type="",
        skip_retrieval=False,
        canned_response="",
    )
