"""Tests for agent/responder.py. All LLM calls are mocked."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from agent.classifier import ClassificationResult
from agent.responder import RESPONDER_SYSTEM_PROMPT, ResponderResult, generate_response
from agent.retriever import RetrievalResult
from corpus.chunker import Chunk
from corpus.index import SearchResult


def make_classification(domain="hackerrank", language="en") -> ClassificationResult:
    return ClassificationResult(
        domain=domain, request_type="product_issue", risk_flags=[],
        language=language, detected_language_name="English" if language == "en" else "French",
        search_query="test query", product_area_hint="screen/tests",
        confidence=0.9, reasoning="test",
    )


def make_retrieval(score=0.5) -> RetrievalResult:
    chunk = Chunk(
        "hackerrank/screen/test.md__chunk_0", "hackerrank/screen/test.md",
        "hackerrank", "screen", "HackerRank Test Settings",
        "Tests stay active indefinitely unless expiry is set.",
        "HackerRank Test Settings (screen)",
    )
    result = SearchResult(chunk=chunk, score=score, rank=1)
    return RetrievalResult(
        results=[result], top_score=score,
        domain_used="hackerrank", fallback_used=False, query_used="test expiry"
    )


def make_mock_llm_response(json_data: dict) -> MagicMock:
    mock_content = MagicMock()
    mock_content.text = json.dumps(json_data)
    mock_response = MagicMock()
    mock_response.content = [mock_content]
    return mock_response


VALID_RESPONSE_DATA = {
    "response": "Tests in HackerRank stay active indefinitely unless you set an expiry date.",
    "product_area": "screen/test-settings",
    "justification": "Retrieved from hackerrank/screen/test.md which covers test expiry settings.",
    "confidence": 0.9,
}


@patch("agent.llm_client.get_llm_client")
@patch("agent.llm_client.get_model_name", return_value="anthropic.claude-3-5-haiku-20241022-v1:0")
class TestGenerateResponse:
    def test_returns_responder_result(self, mock_model, mock_client_fn):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_client.messages.create.return_value = make_mock_llm_response(VALID_RESPONSE_DATA)

        result = generate_response(make_classification(), make_retrieval(), "How long do tests stay active?")
        assert isinstance(result, ResponderResult)
        assert result.response != ""

    def test_response_populated_correctly(self, mock_model, mock_client_fn):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_client.messages.create.return_value = make_mock_llm_response(VALID_RESPONSE_DATA)

        result = generate_response(make_classification(), make_retrieval(), "test issue")
        assert "indefinitely" in result.response
        assert result.product_area == "screen/test-settings"
        assert "hackerrank/screen/test.md" in result.justification

    def test_source_doc_from_top_retrieval(self, mock_model, mock_client_fn):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_client.messages.create.return_value = make_mock_llm_response(VALID_RESPONSE_DATA)

        result = generate_response(make_classification(), make_retrieval(), "test")
        assert result.source_doc == "hackerrank/screen/test.md"

    def test_json_parse_failure_graceful_fallback(self, mock_model, mock_client_fn):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_content = MagicMock()
        mock_content.text = "This is not JSON at all"
        mock_response = MagicMock()
        mock_response.content = [mock_content]
        mock_client.messages.create.return_value = mock_response

        result = generate_response(make_classification(), make_retrieval(), "test")
        assert isinstance(result, ResponderResult)
        assert result.response != ""  # Should have fallback, not crash

    def test_multilingual_instruction_in_prompt(self, mock_model, mock_client_fn):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_client.messages.create.return_value = make_mock_llm_response(VALID_RESPONSE_DATA)

        clf = make_classification(domain="visa", language="fr")
        generate_response(clf, make_retrieval(), "Ma carte est bloquée")

        call_args = mock_client.messages.create.call_args
        user_message = call_args.kwargs["messages"][0]["content"]
        assert "French" in user_message  # Language instruction injected

    def test_confidence_clamped(self, mock_model, mock_client_fn):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        data = {**VALID_RESPONSE_DATA, "confidence": 99.0}
        mock_client.messages.create.return_value = make_mock_llm_response(data)

        result = generate_response(make_classification(), make_retrieval(), "test")
        assert 0.0 <= result.confidence <= 1.0


class TestResponderSystemPrompt:
    def test_prompt_forbids_parametric_knowledge(self):
        assert "ONLY" in RESPONDER_SYSTEM_PROMPT
        assert "do NOT use your own knowledge" in RESPONDER_SYSTEM_PROMPT.lower() or \
               "Do NOT use your own knowledge" in RESPONDER_SYSTEM_PROMPT

    def test_prompt_requires_json_output(self):
        assert "JSON" in RESPONDER_SYSTEM_PROMPT

    def test_prompt_has_all_output_fields(self):
        for field in ["response", "product_area", "justification", "confidence"]:
            assert f'"{field}"' in RESPONDER_SYSTEM_PROMPT
