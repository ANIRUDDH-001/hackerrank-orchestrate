"""
Tests for agent/responder.py.
All LLM calls are mocked — tests run without GROQ_API_KEY.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from agent.classifier import ClassificationResult
from agent.responder import RESPONDER_SYSTEM_PROMPT, ResponderResult, generate_response
from agent.retriever import RetrievalResult
from agent.llm_service import LLMResponse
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


def make_mock_llm_response(json_data: dict) -> LLMResponse:
    return LLMResponse(
        text=json.dumps(json_data),
        raw_response=MagicMock(),
        model="test-model",
        provider="groq",
        stop_reason="stop",
    )


VALID_RESPONSE_DATA = {
    "response": "Tests in HackerRank stay active indefinitely unless you set an expiry date.",
    "product_area": "screen/test-settings",
    "justification": "Retrieved from hackerrank/screen/test.md which covers test expiry settings.",
    "confidence": 0.9,
}


@patch("agent.responder.execute_llm_call")
@patch("agent.llm_client.should_use_live_llm")
class TestGenerateResponse:
    def test_returns_responder_result(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        mock_execute.return_value = make_mock_llm_response(VALID_RESPONSE_DATA)

        result = generate_response(make_classification(), make_retrieval(), "How long do tests stay active?")
        assert isinstance(result, ResponderResult)
        assert result.response != ""

    def test_response_populated_correctly(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        mock_execute.return_value = make_mock_llm_response(VALID_RESPONSE_DATA)

        result = generate_response(make_classification(), make_retrieval(), "test issue")
        assert "indefinitely" in result.response
        assert result.product_area == "screen/test-settings"
        assert "hackerrank/screen/test.md" in result.justification

    def test_source_doc_from_top_retrieval(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        mock_execute.return_value = make_mock_llm_response(VALID_RESPONSE_DATA)

        result = generate_response(make_classification(), make_retrieval(), "test")
        assert result.source_doc == "hackerrank/screen/test.md"

    def test_json_parse_failure_graceful_fallback(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        mock_execute.return_value = LLMResponse(
            text="This is not JSON at all",
            raw_response=MagicMock(),
            model="test",
            provider="groq",
        )

        result = generate_response(make_classification(), make_retrieval(), "test")
        assert isinstance(result, ResponderResult)
        assert result.response != ""  # Should have fallback, not crash

    def test_multilingual_instruction_in_prompt(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        mock_execute.return_value = make_mock_llm_response(VALID_RESPONSE_DATA)

        clf = make_classification(domain="visa", language="fr")
        generate_response(clf, make_retrieval(), "Ma carte est bloquée")

        call_args = mock_execute.call_args
        config = call_args.args[0]
        assert "French" in config.user_message  # Language instruction injected

    def test_confidence_clamped(self, mock_should_use, mock_execute):
        mock_should_use.return_value = True
        data = {**VALID_RESPONSE_DATA, "confidence": 99.0}
        mock_execute.return_value = make_mock_llm_response(data)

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
