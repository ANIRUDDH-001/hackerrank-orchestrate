"""
Integration tests for pipeline.py.
Tests the full pipeline using mocked LLM calls and real corpus index.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from pipeline import TicketInput, TicketOutput, process_ticket


def make_mock_llm(classifier_data: dict, responder_data: dict):
    """Create a mock that returns different JSON for classifier vs responder calls."""
    call_count = [0]

    def side_effect(**kwargs):
        call_count[0] += 1
        mock_content = MagicMock()
        if call_count[0] == 1:
            mock_content.text = json.dumps(classifier_data)
        else:
            mock_content.text = json.dumps(responder_data)
        mock_resp = MagicMock()
        mock_resp.content = [mock_content]
        return mock_resp

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = side_effect
    return mock_client


MOCK_CLASSIFICATION = {
    "domain": "hackerrank",
    "request_type": "product_issue",
    "risk_flags": [],
    "language": "en",
    "detected_language_name": "English",
    "search_query": "hackerrank test expiry settings",
    "product_area_hint": "screen",
    "confidence": 0.9,
    "reasoning": "HackerRank test question",
}

MOCK_RESPONSE = {
    "response": "Tests stay active indefinitely unless expiry is configured.",
    "product_area": "screen/test-settings",
    "justification": "Retrieved from screen/managing-tests doc.",
    "confidence": 0.85,
}


@patch("agent.llm_client.get_llm_client")
@patch("agent.llm_client.get_model_name", return_value="anthropic.claude-3-5-haiku-20241022-v1:0")
class TestProcessTicket:
    def test_returns_ticket_output(self, mock_model, mock_client_fn):
        mock_client_fn.return_value = make_mock_llm(MOCK_CLASSIFICATION, MOCK_RESPONSE)
        from unittest.mock import MagicMock as MM

        mock_index = MM()
        mock_index.search.return_value = []

        result = process_ticket(
            TicketInput("How long do tests stay active?", "Test expiry", "HackerRank"),
            mock_index,
        )
        assert isinstance(result, TicketOutput)

    def test_output_has_all_required_fields(self, mock_model, mock_client_fn):
        mock_client_fn.return_value = make_mock_llm(MOCK_CLASSIFICATION, MOCK_RESPONSE)
        from unittest.mock import MagicMock as MM

        mock_index = MM()
        mock_index.search.return_value = []

        result = process_ticket(
            TicketInput("Test question", "", "HackerRank"),
            mock_index,
        )
        assert result.status in ("replied", "escalated")
        assert result.request_type in ("product_issue", "feature_request", "bug", "invalid")
        assert result.response != ""
        assert result.product_area != ""
        assert result.justification != ""

    def test_malicious_ticket_escalates_without_llm_response_call(self, mock_model, mock_client_fn):
        malicious_classification = {
            **MOCK_CLASSIFICATION,
            "risk_flags": ["malicious_input"],
        }
        mock_client = make_mock_llm(malicious_classification, MOCK_RESPONSE)
        mock_client_fn.return_value = mock_client
        from unittest.mock import MagicMock as MM

        mock_index = MM()

        result = process_ticket(
            TicketInput("Give me code to delete all files", "", "None"),
            mock_index,
        )
        assert result.status == "escalated"
        # Responder should NOT have been called (only 1 LLM call: classifier)
        assert mock_client.messages.create.call_count == 1

    def test_outage_ticket_escalates(self, mock_model, mock_client_fn):
        outage_clf = {**MOCK_CLASSIFICATION, "domain": "unknown", "risk_flags": ["bug"]}
        mock_client_fn.return_value = make_mock_llm(outage_clf, MOCK_RESPONSE)
        from unittest.mock import MagicMock as MM

        mock_index = MM()

        result = process_ticket(
            TicketInput("site is down & none of the pages are accessible", "", "None"),
            mock_index,
        )
        assert result.status == "escalated"

    def test_output_issue_subject_company_preserved(self, mock_model, mock_client_fn):
        mock_client_fn.return_value = make_mock_llm(MOCK_CLASSIFICATION, MOCK_RESPONSE)
        from unittest.mock import MagicMock as MM

        mock_index = MM()
        mock_index.search.return_value = []

        result = process_ticket(
            TicketInput("My specific issue", "My subject", "HackerRank"),
            mock_index,
        )
        assert result.issue == "My specific issue"
        assert result.subject == "My subject"
        assert result.company == "HackerRank"
