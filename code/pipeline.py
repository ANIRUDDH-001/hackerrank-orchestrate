from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from agent.classifier import ClassificationResult, classify_ticket
from agent.responder import ResponderResult, generate_response
from agent.retriever import RetrievalResult, retrieve
from agent.router import ESCALATE, REPLY, RouterResult, route_ticket
from agent.validator import validate_grounded_response
from corpus.index import CorpusIndex

logger = logging.getLogger(__name__)

RETRIEVAL_THRESHOLD = float(os.environ.get("SENTINEL_RETRIEVAL_THRESHOLD", "0.1"))
RESPONSE_VALIDATION_THRESHOLD = float(
    os.environ.get("SENTINEL_RESPONSE_VALIDATION_THRESHOLD", str(RETRIEVAL_THRESHOLD))
)


@dataclass
class TicketInput:
    """One row from support_issues/support_issues.csv."""

    issue: str
    subject: str
    company: str


@dataclass
class TicketOutput:
    """One row written to support_issues/output.csv."""

    issue: str
    subject: str
    company: str
    response: str
    product_area: str
    status: str
    request_type: str
    justification: str


def process_ticket(ticket: TicketInput, index: CorpusIndex) -> TicketOutput:
    logger.info(
        "Processing ticket: company=%r issue_preview=%r",
        ticket.company,
        ticket.issue[:60],
    )

    try:
        classification: ClassificationResult = classify_ticket(
            issue=ticket.issue,
            subject=ticket.subject,
            company=ticket.company,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Classifier failed: %s", exc)
        return _make_error_output(ticket, str(exc))

    router_result_l1: RouterResult = route_ticket(
        classification=classification,
        issue_text=ticket.issue,
        retrieval_top_score=0.0,
        retrieval_threshold=RETRIEVAL_THRESHOLD,
        retrieval_attempted=False,
    )

    if router_result_l1.skip_retrieval:
        return TicketOutput(
            issue=ticket.issue,
            subject=ticket.subject,
            company=ticket.company,
            response=router_result_l1.canned_response,
            product_area=_resolve_product_area(classification=classification, retrieval=None, responder=None),
            status=router_result_l1.decision,
            request_type=classification.request_type,
            justification=_build_justification(
                router_result=router_result_l1,
                classification=classification,
                retrieval=None,
                responder=None,
            ),
        )

    try:
        retrieval: RetrievalResult = retrieve(classification=classification, index=index)
    except Exception as exc:  # noqa: BLE001
        logger.error("Retriever failed: %s", exc)
        return _make_error_output(ticket, str(exc))

    router_result_l2: RouterResult = route_ticket(
        classification=classification,
        issue_text=ticket.issue,
        retrieval_top_score=retrieval.top_score,
        retrieval_threshold=RETRIEVAL_THRESHOLD,
        retrieval_attempted=True,
    )

    if router_result_l2.decision == ESCALATE:
        return TicketOutput(
            issue=ticket.issue,
            subject=ticket.subject,
            company=ticket.company,
            response=router_result_l2.canned_response,
            product_area=_resolve_product_area(classification=classification, retrieval=retrieval, responder=None),
            status=ESCALATE,
            request_type=classification.request_type,
            justification=_build_justification(
                router_result=router_result_l2,
                classification=classification,
                retrieval=retrieval,
                responder=None,
            ),
        )

    try:
        responder_result: ResponderResult = generate_response(
            classification=classification,
            retrieval=retrieval,
            issue=ticket.issue,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Responder failed: %s", exc)
        return _make_error_output(ticket, str(exc))

    product_area = _resolve_product_area(
        classification=classification,
        retrieval=retrieval,
        responder=responder_result,
    )
    validation = validate_grounded_response(
        response_text=responder_result.response,
        product_area=product_area,
        retrieval=retrieval,
        min_score=RESPONSE_VALIDATION_THRESHOLD,
    )
    if not validation.is_valid:
        logger.warning("Escalating after response validation failure: %s", validation.reason)
        validation_router = RouterResult(
            decision=ESCALATE,
            reason=f"Generated response rejected by validation: {validation.reason}",
            escalation_type="response_validation_failed",
            skip_retrieval=False,
            canned_response=(
                "We found potentially incomplete support evidence for this request, so a human "
                "agent will follow up rather than risk an inaccurate reply."
            ),
        )
        return TicketOutput(
            issue=ticket.issue,
            subject=ticket.subject,
            company=ticket.company,
            response=validation_router.canned_response,
            product_area=product_area,
            status=ESCALATE,
            request_type=classification.request_type,
            justification=_build_justification(
                router_result=validation_router,
                classification=classification,
                retrieval=retrieval,
                responder=responder_result,
            ),
        )

    return TicketOutput(
        issue=ticket.issue,
        subject=ticket.subject,
        company=ticket.company,
        response=responder_result.response,
        product_area=product_area,
        status=REPLY,
        request_type=classification.request_type,
        justification=_build_justification(
            router_result=router_result_l2,
            classification=classification,
            retrieval=retrieval,
            responder=responder_result,
        ),
    )


def _resolve_product_area(
    *,
    classification: ClassificationResult,
    retrieval: RetrievalResult | None,
    responder: ResponderResult | None,
) -> str:
    if responder and responder.product_area.strip():
        raw = responder.product_area.strip().replace("\\", "/")
        return _clean_product_area_path(raw)
    if retrieval and retrieval.results:
        raw = retrieval.results[0].chunk.product_area
        return _clean_product_area_path(raw)
    if classification.product_area_hint.strip() and classification.product_area_hint != "general":
        raw = classification.product_area_hint.strip().replace("\\", "/")
        return _clean_product_area_path(raw)
    if classification.domain != "unknown":
        return classification.domain
    return "unknown"


def _clean_product_area_path(value: str) -> str:
    """Strip corpus file paths down to the last 2 path segments for readability.

    E.g. 'data/hackerrank/hackerrank_community/subscriptions-payments-and-billing'
         becomes 'community/billing'.
    """
    value = value.strip().replace("\\", "/")
    if value.startswith("data/"):
        segments = [s for s in value.split("/") if s]
        if len(segments) >= 2:
            last_two = segments[-2:]
            # Further clean: strip common prefixes like 'hackerrank_'
            cleaned = []
            for seg in last_two:
                # Remove product name prefixes (e.g. hackerrank_community -> community)
                for prefix in ("hackerrank_", "claude_", "visa_"):
                    if seg.startswith(prefix):
                        seg = seg[len(prefix):]
                        break
                # Convert kebab-case verbose names to shorter form
                seg = seg.replace("subscriptions-payments-and-", "")
                seg = seg.replace("subscriptions-and-", "")
                cleaned.append(seg)
            return "/".join(cleaned)
        return segments[-1] if segments else value
    return value


def _build_justification(
    router_result: RouterResult,
    classification: ClassificationResult,
    retrieval: RetrievalResult | None,
    responder: ResponderResult | None,
) -> str:
    parts = [router_result.reason]
    parts.append(
        f"Domain: {classification.domain} | Type: {classification.request_type} | "
        f"Language: {classification.detected_language_name}"
    )

    if classification.risk_flags:
        parts.append(f"Risk flags: {', '.join(classification.risk_flags)}")

    if retrieval is not None:
        parts.append(
            f"Retrieval: query='{retrieval.query_used}' | domain_used={retrieval.domain_used} | "
            f"top_score={retrieval.top_score:.3f} | fallback_used={retrieval.fallback_used}"
        )
        if retrieval.results:
            top_result = retrieval.results[0]
            parts.append(
                f"Top source: {top_result.chunk.doc_id} | area={top_result.chunk.product_area} | "
                f"score={top_result.score:.3f}"
            )
    else:
        parts.append("Top source: none | pre-retrieval escalation")

    if responder and responder.justification:
        parts.append(responder.justification)

    return " | ".join(parts)


def _make_error_output(ticket: TicketInput, error_msg: str) -> TicketOutput:
    logger.error("Pipeline error, escalating: %s", error_msg)
    return TicketOutput(
        issue=ticket.issue,
        subject=ticket.subject,
        company=ticket.company,
        response=(
            "We encountered an error processing your request. "
            "A human agent will review and respond to your ticket."
        ),
        product_area="unknown",
        status=ESCALATE,
        request_type="product_issue",
        justification=f"Pipeline error: {error_msg[:160]}",
    )
