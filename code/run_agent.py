"""Mock-only helper for local CLI testing.

This file is intentionally not part of the submission path. It patches the
live LLM client with deterministic mock responses and then delegates to the
canonical `main.main()` entrypoint so the CLI path can be exercised offline.
"""
from __future__ import annotations

import json
import sys
from unittest.mock import MagicMock

from agent import llm_client

MOCK_CLASSIFICATION = {
    "domain": "hackerrank",
    "request_type": "product_issue",
    "risk_flags": [],
    "language": "en",
    "detected_language_name": "English",
    "search_query": "hackerrank general support",
    "product_area_hint": "screen",
    "confidence": 0.9,
    "reasoning": "Mocked classification for local CLI testing.",
}

MOCK_RESPONSE = {
    "response": "This is a deterministic local test response.",
    "product_area": "screen",
    "justification": "Mocked response (no external API used).",
    "confidence": 0.9,
}


def make_mock_llm(classifier_data: dict, responder_data: dict):
    call_count = [0]

    def side_effect(**kwargs):
        call_count[0] += 1
        mock_content = MagicMock()
        mock_content.text = json.dumps(classifier_data if call_count[0] == 1 else responder_data)
        mock_response = MagicMock()
        mock_response.content = [mock_content]
        return mock_response

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = side_effect
    return mock_client


def main():
    mock_client = make_mock_llm(MOCK_CLASSIFICATION, MOCK_RESPONSE)
    llm_client.get_llm_client = lambda: mock_client
    from main import main as sentinel_main

    return sentinel_main()


if __name__ == "__main__":
    sys.exit(main())
