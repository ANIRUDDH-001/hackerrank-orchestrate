"""
Tests for agent/classifier.py.
All LLM calls are mocked — tests run without ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from agent.classifier import (
    CLASSIFIER_SYSTEM_PROMPT,
    ClassificationResult,
    build_minimal_classification,
    classify_ticket,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_mock_response(json_data: dict) -> MagicMock:
    """Create a mock Anthropic API response containing the given JSON data."""
    mock_content = MagicMock()
    mock_content.text = json.dumps(json_data)
    mock_response = MagicMock()
    mock_response.content = [mock_content]
    return mock_response


VALID_CLASSIFICATION = {
    "domain": "hackerrank",
    "request_type": "product_issue",
    "risk_flags": [],
    "language": "en",
    "detected_language_name": "English",
    "search_query": "hackerrank test expiry settings",
    "product_area_hint": "screen/tests",
    "confidence": 0.9,
    "reasoning": "User asks about test expiry in HackerRank.",
}


# ---------------------------------------------------------------------------
# classify_ticket — main test class
# ---------------------------------------------------------------------------


@patch("agent.llm_client.get_llm_client")
class TestClassifyTicket:
    def test_returns_classification_result(self, mock_get_client):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        mock_client.messages.create.return_value = make_mock_response(VALID_CLASSIFICATION)

        result = classify_ticket(
            issue="How long do tests stay active?",
            subject="Test expiry",
            company="HackerRank",
        )

        assert isinstance(result, ClassificationResult)
        assert result.domain == "hackerrank"
        assert result.request_type == "product_issue"
        assert result.risk_flags == []

    def test_company_field_overrides_domain(self, mock_get_client):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        wrong_domain_data = {**VALID_CLASSIFICATION, "domain": "visa"}  # LLM says visa
        mock_client.messages.create.return_value = make_mock_response(wrong_domain_data)

        result = classify_ticket(
            issue="How long do tests stay active?",
            subject="",
            company="HackerRank",  # Company field says hackerrank
        )
        # Company field must win
        assert result.domain == "hackerrank"

    def test_invalid_domain_falls_back_to_unknown(self, mock_get_client):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        bad_data = {**VALID_CLASSIFICATION, "domain": "totally_invalid_domain"}
        mock_client.messages.create.return_value = make_mock_response(bad_data)

        result = classify_ticket("issue", "", "None")
        assert result.domain == "unknown"

    def test_invalid_request_type_falls_back(self, mock_get_client):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        bad_data = {**VALID_CLASSIFICATION, "request_type": "nonsense"}
        mock_client.messages.create.return_value = make_mock_response(bad_data)

        result = classify_ticket("issue", "", "Claude")
        assert result.request_type == "product_issue"

    def test_unknown_risk_flags_filtered_out(self, mock_get_client):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        data = {**VALID_CLASSIFICATION, "risk_flags": ["fraud", "made_up_flag"]}
        mock_client.messages.create.return_value = make_mock_response(data)

        result = classify_ticket("issue", "", "Visa")
        assert "fraud" in result.risk_flags
        assert "made_up_flag" not in result.risk_flags

    def test_confidence_clamped_to_0_1(self, mock_get_client):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        data = {**VALID_CLASSIFICATION, "confidence": 5.0}  # Out of range
        mock_client.messages.create.return_value = make_mock_response(data)

        result = classify_ticket("issue", "", "Claude")
        assert 0.0 <= result.confidence <= 1.0

    def test_raises_value_error_without_api_key(self, mock_get_client, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.setenv("SENTINEL_LLM_PROVIDER", "anthropic")
        mock_get_client.side_effect = ValueError("ANTHROPIC_API_KEY environment variable not set")
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            classify_ticket("issue", "", "HackerRank")

    def test_multilingual_flag_for_french_ticket(self, mock_get_client):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        french_data = {
            **VALID_CLASSIFICATION,
            "domain": "visa",
            "language": "fr",
            "detected_language_name": "French",
            "risk_flags": ["multilingual"],
        }
        mock_client.messages.create.return_value = make_mock_response(french_data)

        result = classify_ticket(
            issue="Ma carte Visa a été bloquée pendant mon voyage.",
            subject="",
            company="Visa",
        )
        assert "multilingual" in result.risk_flags
        assert result.language == "fr"

    def test_raises_runtime_error_on_bad_json(self, mock_get_client):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        mock_content = MagicMock()
        mock_content.text = "This is not JSON at all"
        mock_response = MagicMock()
        mock_response.content = [mock_content]
        mock_client.messages.create.return_value = mock_response

        with pytest.raises(RuntimeError, match="non-JSON"):
            classify_ticket("issue", "", "Claude")

    def test_json_with_markdown_fences_parsed(self, mock_get_client):
        """Model wraps JSON in ```json ... ``` fences — should still parse."""
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        fenced = "```json\n" + json.dumps(VALID_CLASSIFICATION) + "\n```"
        mock_content = MagicMock()
        mock_content.text = fenced
        mock_response = MagicMock()
        mock_response.content = [mock_content]
        mock_client.messages.create.return_value = mock_response

        result = classify_ticket("How long do tests stay active?", "Test expiry", "HackerRank")
        assert result.domain == "hackerrank"

    def test_single_llm_call_made(self, mock_get_client):
        """classify_ticket must make exactly ONE API call."""
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        mock_client.messages.create.return_value = make_mock_response(VALID_CLASSIFICATION)

        classify_ticket("issue text", "subject", "HackerRank")

        assert mock_client.messages.create.call_count == 1

    def test_model_override_respected(self, mock_get_client):
        """Explicit model parameter must be passed to the API call."""
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        mock_client.messages.create.return_value = make_mock_response(VALID_CLASSIFICATION)

        classify_ticket("issue", "", "HackerRank", model="claude-3-haiku-20240307")

        call_kwargs = mock_client.messages.create.call_args
        assert call_kwargs.kwargs.get("model") == "claude-3-haiku-20240307"

    def test_confidence_negative_clamped(self, mock_get_client):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        data = {**VALID_CLASSIFICATION, "confidence": -0.5}
        mock_client.messages.create.return_value = make_mock_response(data)

        result = classify_ticket("issue", "", "Claude")
        assert result.confidence >= 0.0

    def test_all_risk_flags_accepted(self, mock_get_client):
        """Every known risk flag must pass the filter unchanged."""
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        all_flags = [
            "fraud", "identity_theft", "security_vuln", "malicious_input",
            "account_takeover", "billing_dispute", "data_privacy",
            "low_info", "out_of_scope", "multilingual",
        ]
        data = {**VALID_CLASSIFICATION, "risk_flags": all_flags}
        mock_client.messages.create.return_value = make_mock_response(data)

        result = classify_ticket("issue", "", "HackerRank")
        assert set(result.risk_flags) == set(all_flags)


# ---------------------------------------------------------------------------
# build_minimal_classification
# ---------------------------------------------------------------------------


class TestBuildMinimalClassification:
    def test_hackerrank_company(self):
        result = build_minimal_classification("HackerRank", "test issue")
        assert result.domain == "hackerrank"

    def test_claude_company(self):
        result = build_minimal_classification("Claude", "test issue")
        assert result.domain == "claude"

    def test_visa_company(self):
        result = build_minimal_classification("Visa", "test issue")
        assert result.domain == "visa"

    def test_unknown_company(self):
        result = build_minimal_classification("Unknown", "test issue")
        assert result.domain == "unknown"

    def test_no_llm_call(self):
        """build_minimal_classification must never import anthropic or make API calls."""
        # If it did call anthropic without a key it would raise; no env var needed here.
        result = build_minimal_classification("HackerRank", "some issue text")
        assert isinstance(result, ClassificationResult)

    def test_custom_request_type(self):
        result = build_minimal_classification("Claude", "need feature", request_type="feature_request")
        assert result.request_type == "feature_request"

    def test_custom_risk_flags(self):
        result = build_minimal_classification("Visa", "stolen", risk_flags=["fraud"])
        assert result.risk_flags == ["fraud"]

    def test_default_language_is_english(self):
        result = build_minimal_classification("HackerRank", "test")
        assert result.language == "en"
        assert result.detected_language_name == "English"

    def test_confidence_is_0_5(self):
        result = build_minimal_classification("Claude", "test")
        assert result.confidence == 0.5


# ---------------------------------------------------------------------------
# CLASSIFIER_SYSTEM_PROMPT content checks
# ---------------------------------------------------------------------------


class TestClassifierSystemPrompt:
    def test_prompt_contains_all_domains(self):
        for domain in ["hackerrank", "claude", "visa", "unknown"]:
            assert domain in CLASSIFIER_SYSTEM_PROMPT

    def test_prompt_contains_all_request_types(self):
        for rt in ["product_issue", "feature_request", "bug", "invalid"]:
            assert rt in CLASSIFIER_SYSTEM_PROMPT

    def test_prompt_contains_all_risk_flags(self):
        for flag in [
            "fraud", "identity_theft", "security_vuln", "malicious_input",
            "account_takeover", "billing_dispute", "data_privacy",
            "low_info", "out_of_scope", "multilingual",
        ]:
            assert flag in CLASSIFIER_SYSTEM_PROMPT

    def test_prompt_is_non_empty(self):
        assert len(CLASSIFIER_SYSTEM_PROMPT) > 100

    def test_prompt_instructs_json_only(self):
        assert "JSON" in CLASSIFIER_SYSTEM_PROMPT

    def test_prompt_says_no_routing(self):
        assert "routing" in CLASSIFIER_SYSTEM_PROMPT.lower()
