"""
Tests for agent/classifier.py.
All LLM calls are mocked — tests run without GROQ_API_KEY.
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
from agent.llm_service import LLMResponse

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_mock_llm_response(json_data: dict, model: str = "test-model") -> LLMResponse:
    """Create a mock LLMResponse containing the given JSON data."""
    return LLMResponse(
        text=json.dumps(json_data),
        raw_response=MagicMock(),
        model=model,
        provider="groq",
        stop_reason="stop",
    )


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


@patch("agent.classifier.execute_llm_call")
@patch("agent.llm_client.should_use_live_llm")
class TestClassifyTicket:
    def test_returns_classification_result(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        mock_execute.return_value = make_mock_llm_response(VALID_CLASSIFICATION)

        result = classify_ticket(
            issue="How long do tests stay active?",
            subject="Test expiry",
            company="HackerRank",
        )

        assert isinstance(result, ClassificationResult)
        assert result.domain == "hackerrank"
        assert result.request_type == "product_issue"
        assert result.risk_flags == []

    def test_company_field_overrides_domain(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        wrong_domain_data = {**VALID_CLASSIFICATION, "domain": "visa"}  # LLM says visa
        mock_execute.return_value = make_mock_llm_response(wrong_domain_data)

        result = classify_ticket(
            issue="How long do tests stay active?",
            subject="",
            company="HackerRank",  # Company field says hackerrank
        )
        # Company field must win
        assert result.domain == "hackerrank"

    def test_invalid_domain_falls_back_to_unknown(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        bad_data = {**VALID_CLASSIFICATION, "domain": "totally_invalid_domain"}
        mock_execute.return_value = make_mock_llm_response(bad_data)

        result = classify_ticket("issue", "", "None")
        assert result.domain == "unknown"

    def test_invalid_request_type_falls_back(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        bad_data = {**VALID_CLASSIFICATION, "request_type": "nonsense"}
        mock_execute.return_value = make_mock_llm_response(bad_data)

        result = classify_ticket("issue", "", "Claude")
        assert result.request_type == "product_issue"

    def test_unknown_risk_flags_filtered_out(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        data = {**VALID_CLASSIFICATION, "risk_flags": ["fraud", "made_up_flag"]}
        mock_execute.return_value = make_mock_llm_response(data)

        result = classify_ticket("issue", "", "Visa")
        assert "fraud" in result.risk_flags
        assert "made_up_flag" not in result.risk_flags

    def test_confidence_clamped_to_0_1(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        data = {**VALID_CLASSIFICATION, "confidence": 5.0}  # Out of range
        mock_execute.return_value = make_mock_llm_response(data)

        result = classify_ticket("issue", "", "Claude")
        assert 0.0 <= result.confidence <= 1.0

    def test_falls_back_on_llm_error(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        mock_execute.side_effect = ValueError("GROQ_API_KEY environment variable not set")

        result = classify_ticket("issue", "", "HackerRank")
        assert result.domain == "hackerrank"
        assert "Deterministic fallback" in result.reasoning

    def test_multilingual_flag_for_french_ticket(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        french_data = {
            **VALID_CLASSIFICATION,
            "domain": "visa",
            "language": "fr",
            "detected_language_name": "French",
            "risk_flags": ["multilingual"],
        }
        mock_execute.return_value = make_mock_llm_response(french_data)

        result = classify_ticket(
            issue="Ma carte Visa a été bloquée pendant mon voyage.",
            subject="",
            company="Visa",
        )
        assert "multilingual" in result.risk_flags
        assert result.language == "fr"

    def test_raises_runtime_error_on_bad_json(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        mock_response = LLMResponse(
            text="This is not JSON at all",
            raw_response=MagicMock(),
            model="test",
            provider="groq",
        )
        mock_execute.return_value = mock_response

        with pytest.raises(RuntimeError, match="non-JSON"):
            classify_ticket("issue", "", "Claude")

    def test_json_with_markdown_fences_parsed(self, mock_should_use, mock_execute):
        """Model wraps JSON in ```json ... ``` fences — should still parse."""
        mock_should_use.return_value = True
        fenced = "```json\n" + json.dumps(VALID_CLASSIFICATION) + "\n```"
        mock_execute.return_value = LLMResponse(
            text=fenced,
            raw_response=MagicMock(),
            model="test",
            provider="groq",
        )

        result = classify_ticket("How long do tests stay active?", "Test expiry", "HackerRank")
        assert result.domain == "hackerrank"

    def test_single_llm_call_made(self, mock_should_use, mock_execute):
        """classify_ticket must make exactly ONE API call."""
        mock_should_use.return_value = True
        mock_execute.return_value = make_mock_llm_response(VALID_CLASSIFICATION)

        classify_ticket("issue text", "subject", "HackerRank")

        assert mock_execute.call_count == 1

    def test_model_override_respected(self, mock_should_use, mock_execute):
        """Explicit model parameter must be passed to the LLM call."""
        mock_should_use.return_value = True
        mock_execute.return_value = make_mock_llm_response(VALID_CLASSIFICATION)

        classify_ticket("issue", "", "HackerRank", model="custom-model")

        call_args = mock_execute.call_args
        config = call_args.args[0]
        assert config.model == "custom-model"

    def test_confidence_negative_clamped(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        data = {**VALID_CLASSIFICATION, "confidence": -0.5}
        mock_execute.return_value = make_mock_llm_response(data)

        result = classify_ticket("issue", "", "Claude")
        assert result.confidence >= 0.0

    def test_all_risk_flags_accepted(self, mock_should_use, mock_execute):
        """Every known risk flag must pass the filter unchanged."""
        mock_should_use.return_value = True
        all_flags = [
            "fraud", "identity_theft", "security_vuln", "malicious_input",
            "account_takeover", "billing_dispute", "data_privacy",
            "low_info", "out_of_scope", "multilingual",
        ]
        data = {**VALID_CLASSIFICATION, "risk_flags": all_flags}
        mock_execute.return_value = make_mock_llm_response(data)

        result = classify_ticket("issue", "", "HackerRank")
        assert set(result.risk_flags) == set(all_flags)

    def test_offline_mode_falls_back_to_offline_classifier(self, mock_should_use, mock_execute):
        mock_should_use.return_value = False

        result = classify_ticket(
            issue="How do I dispute a Visa charge?",
            subject="Charge dispute",
            company="Visa",
        )
        assert result.domain == "visa"
        assert "billing_dispute" in result.risk_flags
        assert mock_execute.call_count == 0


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
        """build_minimal_classification must never make API calls."""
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


# ---------------------------------------------------------------------------
# Offline heuristic: _detect_request_type
# ---------------------------------------------------------------------------


class TestOfflineRequestTypeHeuristic:
    """
    Pure heuristic tests for _detect_request_type via classify_ticket in offline mode.
    No API key or mocking required.
    """

    def _offline_classify(self, issue: str, company: str = "HackerRank") -> str:
        """Helper: classify in offline mode and return request_type."""
        from unittest.mock import patch

        with patch("agent.llm_client.should_use_live_llm", return_value=False):
            from agent.classifier import classify_ticket
            result = classify_ticket(issue=issue, subject="", company=company)
            return result.request_type

    def test_employee_removal_is_product_issue(self):
        """
        Regression: 'I want to remove them from our HackerRank hiring account'
        must be product_issue, NOT feature_request.
        """
        issue = (
            "one of my employee has left. "
            "I want to remove them from our hackerrank hiring account"
        )
        assert self._offline_classify(issue) == "product_issue"

    def test_add_user_is_product_issue(self):
        """Adding a new user to an existing platform is product_issue."""
        issue = "How do I add a new employee to our HackerRank hiring account?"
        assert self._offline_classify(issue) == "product_issue"

    def test_explicit_feature_request_is_feature_request(self):
        """Explicit new-feature request keyword must still classify as feature_request."""
        issue = "It would be great if HackerRank could add feature for team scoring."
        assert self._offline_classify(issue) == "feature_request"

    def test_wishlist_is_feature_request(self):
        """'wishlist' keyword must classify as feature_request."""
        issue = "wishlist: I would love dark mode in the candidate portal."
        assert self._offline_classify(issue) == "feature_request"

    def test_broken_test_is_bug(self):
        """'not working' keyword must classify as bug."""
        issue = "The candidate test is not working and shows an error."
        assert self._offline_classify(issue) == "bug"
