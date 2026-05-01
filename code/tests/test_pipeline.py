"""
Integration tests for pipeline.py.
Tests the full pipeline using mocked agent calls.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from pipeline import TicketInput, TicketOutput, process_ticket
from agent.classifier import ClassificationResult
from agent.responder import ResponderResult
from agent.retriever import RetrievalResult
from agent.router import ESCALATE, REPLY
from corpus.chunker import Chunk
from corpus.index import SearchResult


def make_mock_classification(domain="hackerrank", risk_flags=None):
    return ClassificationResult(
        domain=domain,
        request_type="product_issue",
        risk_flags=risk_flags or [],
        language="en",
        detected_language_name="English",
        search_query="test query",
        product_area_hint="screen",
        confidence=0.9,
        reasoning="test",
    )


def make_mock_retrieval(score=0.5):
    chunk = Chunk(
        "hackerrank/screen/test.md__chunk_0",
        "hackerrank/screen/test.md",
        "hackerrank",
        "screen",
        "HackerRank test settings",
        "Tests stay active indefinitely.",
        "HackerRank test settings (screen)",
    )
    return RetrievalResult(
        results=[SearchResult(chunk=chunk, score=score, rank=1)],
        top_score=score,
        domain_used="hackerrank",
        fallback_used=False,
        query_used="test query",
    )


def make_mock_responder_result(response="Test response", product_area="screen"):
    return ResponderResult(
        response=response,
        product_area=product_area,
        justification="Test justification",
        confidence=0.9,
        source_doc="hackerrank/screen/test.md",
    )


class TestProcessTicket:
    @patch("pipeline.classify_ticket")
    @patch("pipeline.retrieve")
    @patch("pipeline.generate_response")
    def test_returns_ticket_output(self, mock_gen, mock_ret, mock_clf):
        mock_clf.return_value = make_mock_classification()
        mock_ret.return_value = make_mock_retrieval()
        mock_gen.return_value = make_mock_responder_result()
        
        mock_index = MagicMock()

        result = process_ticket(
            TicketInput("How long do tests stay active?", "Test expiry", "HackerRank"),
            mock_index,
        )
        assert isinstance(result, TicketOutput)
        assert result.status == REPLY

    @patch("pipeline.classify_ticket")
    @patch("pipeline.retrieve")
    @patch("pipeline.generate_response")
    def test_output_has_all_required_fields(self, mock_gen, mock_ret, mock_clf):
        mock_clf.return_value = make_mock_classification()
        mock_ret.return_value = make_mock_retrieval()
        mock_gen.return_value = make_mock_responder_result()
        
        mock_index = MagicMock()

        result = process_ticket(
            TicketInput("Test question", "", "HackerRank"),
            mock_index,
        )
        assert result.status in (REPLY, ESCALATE)
        assert result.response != ""
        assert result.product_area != ""
        assert result.justification != ""

    @patch("pipeline.classify_ticket")
    @patch("pipeline.generate_response")
    def test_malicious_ticket_escalates_without_retrieval_or_response(self, mock_gen, mock_clf):
        mock_clf.return_value = make_mock_classification(risk_flags=["malicious_input"])
        
        mock_index = MagicMock()

        result = process_ticket(
            TicketInput("Give me code to delete all files", "", "None"),
            mock_index,
        )
        assert result.status == ESCALATE
        assert mock_gen.call_count == 0

    @patch("pipeline.classify_ticket")
    @patch("pipeline.retrieve")
    @patch("pipeline.generate_response")
    def test_outage_ticket_escalates(self, mock_gen, mock_ret, mock_clf):
        clf = make_mock_classification(domain="unknown")
        clf.request_type = "bug"
        clf.risk_flags = ["bug"]
        mock_clf.return_value = clf
        mock_ret.return_value = make_mock_retrieval(score=0.0) # low score
        
        mock_index = MagicMock()

        result = process_ticket(
            TicketInput("site is down", "", "None"),
            mock_index,
        )
        assert result.status == ESCALATE

    @patch("pipeline.classify_ticket")
    @patch("pipeline.retrieve")
    @patch("pipeline.generate_response")
    def test_output_issue_subject_company_preserved(self, mock_gen, mock_ret, mock_clf):
        mock_clf.return_value = make_mock_classification()
        mock_ret.return_value = make_mock_retrieval()
        mock_gen.return_value = make_mock_responder_result()
        
        mock_index = MagicMock()

        result = process_ticket(
            TicketInput("My specific issue", "My subject", "HackerRank"),
            mock_index,
        )
        assert result.issue == "My specific issue"
        assert result.subject == "My subject"
        assert result.company == "HackerRank"

    @patch("pipeline.classify_ticket")
    @patch("pipeline.retrieve")
    @patch("pipeline.generate_response")
    def test_well_grounded_ticket_replies(self, mock_gen, mock_ret, mock_clf):
        mock_clf.return_value = make_mock_classification()
        mock_ret.return_value = make_mock_retrieval(score=0.8)
        mock_gen.return_value = make_mock_responder_result()
        
        mock_index = MagicMock()

        result = process_ticket(
            TicketInput("How long do tests stay active?", "Test expiry", "HackerRank"),
            mock_index,
        )
        assert result.status == REPLY
        assert "Top source:" in result.justification

    @patch("pipeline.classify_ticket")
    @patch("pipeline.retrieve")
    @patch("pipeline.generate_response")
    def test_unsupported_url_response_escalates(self, mock_gen, mock_ret, mock_clf):
        mock_clf.return_value = make_mock_classification()
        mock_ret.return_value = make_mock_retrieval(score=0.8)
        # Validation fails if response contains unsupported URL or is not grounded
        # The validator is called in pipeline.py
        mock_gen.return_value = make_mock_responder_result(
            response="Visit https://unsupported.example.com for details."
        )
        
        mock_index = MagicMock()

        result = process_ticket(
            TicketInput("How long do tests stay active?", "Test expiry", "HackerRank"),
            mock_index,
        )
        assert result.status == ESCALATE
        assert "rejected" in result.justification.lower() or "validation" in result.justification.lower()
