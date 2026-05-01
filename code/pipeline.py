from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from agent.classifier import ClassificationResult, classify_ticket
from agent.responder import ResponderResult, generate_response
from agent.retriever import RetrievalResult, retrieve
from agent.router import ESCALATE, REPLY, RouterResult, route_ticket
from corpus.index import CorpusIndex

logger = logging.getLogger(__name__)

RETRIEVAL_THRESHOLD = float(os.environ.get("SENTINEL_RETRIEVAL_THRESHOLD", "0.1"))


@dataclass
class TicketInput:
    """One row from support_tickets.csv"""

    issue: str
    subject: str
    company: str


@dataclass
class TicketOutput:
    """One row to write to output.csv"""

    issue: str
    subject: str
    company: str
    response: str
    product_area: str
    status: str  # "replied" or "escalated"
    request_type: str  # "product_issue" | "feature_request" | "bug" | "invalid"
    justification: str


def process_ticket(ticket: TicketInput, index: CorpusIndex) -> TicketOutput:
    logger.info(
        f"Processing ticket: company={ticket.company!r}, issue_preview={ticket.issue[:60]!r}"
    )

    # ── Stage 1: Classify ────────────────────────────────────────────────────
    try:
        classification: ClassificationResult = classify_ticket(
            issue=ticket.issue,
            subject=ticket.subject,
            company=ticket.company,
        )
        logger.debug(
            f"Classification: domain={classification.domain}, "
            f"type={classification.request_type}, "
            f"flags={classification.risk_flags}, "
            f"lang={classification.language}, "
            f"confidence={classification.confidence:.2f}"
        )
    except Exception as e:
        logger.error(f"Classifier failed: {e}")
        return _make_error_output(ticket, str(e))

    # ── Stage 2: Route Layer 1 (hard rules, no retrieval) ────────────────────
    router_result_l1: RouterResult = route_ticket(
        classification=classification,
        issue_text=ticket.issue,
        retrieval_top_score=0.0,  # No retrieval yet
        retrieval_threshold=RETRIEVAL_THRESHOLD,
    )

    if router_result_l1.skip_retrieval:
        # Hard rule fired — use canned response, no further processing
        logger.info(f"Hard escalation: {router_result_l1.escalation_type or 'canned_reply'}")
        return TicketOutput(
            issue=ticket.issue,
            subject=ticket.subject,
            company=ticket.company,
            response=router_result_l1.canned_response,
            product_area=_infer_product_area_from_domain(classification.domain),
            status=router_result_l1.decision,
            request_type=classification.request_type,
            justification=_build_justification(
                router_result=router_result_l1,
                classification=classification,
                retrieval=None,
                responder=None,
            ),
        )

    # ── Stage 3: Retrieve ─────────────────────────────────────────────────────
    try:
        retrieval: RetrievalResult = retrieve(classification=classification, index=index)
        logger.debug(
            f"Retrieval: top_score={retrieval.top_score:.3f}, "
            f"domain={retrieval.domain_used}, "
            f"fallback={retrieval.fallback_used}, "
            f"results={len(retrieval.results)}"
        )
    except Exception as e:
        logger.error(f"Retriever failed: {e}")
        return _make_error_output(ticket, str(e))

    # ── Stage 4: Route Layer 2 (retrieval quality check) ─────────────────────
    router_result_l2: RouterResult = route_ticket(
        classification=classification,
        issue_text=ticket.issue,
        retrieval_top_score=retrieval.top_score,
        retrieval_threshold=RETRIEVAL_THRESHOLD,
    )

    if router_result_l2.decision == ESCALATE:
        logger.info(f"Soft escalation (low retrieval): {router_result_l2.escalation_type}")
        return TicketOutput(
            issue=ticket.issue,
            subject=ticket.subject,
            company=ticket.company,
            response=router_result_l2.canned_response,
            product_area=_infer_product_area_from_domain(classification.domain),
            status=ESCALATE,
            request_type=classification.request_type,
            justification=_build_justification(
                router_result=router_result_l2,
                classification=classification,
                retrieval=retrieval,
                responder=None,
            ),
        )

    # ── Stage 5: Respond ──────────────────────────────────────────────────────
    try:
        responder_result: ResponderResult = generate_response(
            classification=classification,
            retrieval=retrieval,
            issue=ticket.issue,
        )
        logger.debug(f"Response generated (confidence={responder_result.confidence:.2f})")
    except Exception as e:
        logger.error(f"Responder failed: {e}")
        return _make_error_output(ticket, str(e))

    return TicketOutput(
        issue=ticket.issue,
        subject=ticket.subject,
        company=ticket.company,
        response=responder_result.response,
        product_area=responder_result.product_area
        or _infer_product_area_from_domain(classification.domain),
        status=REPLY,
        request_type=classification.request_type,
        justification=_build_justification(
            router_result=router_result_l2,
            classification=classification,
            retrieval=retrieval,
            responder=responder_result,
        ),
    )


def _infer_product_area_from_domain(domain: str) -> str:
    """Fallback product area when no better info is available."""
    return {
        "hackerrank": "general_support",
        "claude": "general_support",
        "visa": "general_support",
        "unknown": "general_support",
    }.get(domain, "general_support")


def _build_justification(
    router_result: RouterResult,
    classification: ClassificationResult,
    retrieval: RetrievalResult | None,
    responder: ResponderResult | None,
) -> str:
    """
    Build the justification field for output.csv.
    Always includes: routing decision reason, detected domain, and source doc if available.
    """
    parts = []

    # Routing reason
    parts.append(router_result.reason)

    # Domain + classification info
    parts.append(
        f"Domain: {classification.domain} | "
        f"Type: {classification.request_type} | "
        f"Language: {classification.detected_language_name}"
    )

    # Risk flags if any
    if classification.risk_flags:
        parts.append(f"Risk flags: {', '.join(classification.risk_flags)}")

    # Source document if retrieval happened
    if retrieval and retrieval.results:
        top_doc = retrieval.results[0].chunk.doc_id
        score = retrieval.results[0].score
        parts.append(f"Top source: {top_doc} (score: {score:.3f})")

    # Responder citation if available
    if responder and responder.justification:
        parts.append(responder.justification)

    return " | ".join(parts)


def _make_error_output(ticket: TicketInput, error_msg: str) -> TicketOutput:
    """
    Fallback output when an unexpected error occurs during processing.
    Always escalates — never guesses when something goes wrong.
    """
    logger.error(f"Pipeline error, escalating: {error_msg}")
    return TicketOutput(
        issue=ticket.issue,
        subject=ticket.subject,
        company=ticket.company,
        response=(
            "We encountered an error processing your request. "
            "A human agent will review and respond to your ticket."
        ),
        product_area="general_support",
        status="escalated",
        request_type="product_issue",
        justification=f"Pipeline error: {error_msg[:100]}",
    )
