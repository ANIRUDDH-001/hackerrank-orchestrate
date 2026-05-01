"""Helper to run the SENTINEL agent with a mocked LLM client for local testing.

This script patches `agent.llm_client.get_llm_client` to return a deterministic
mock that avoids external network calls and then invokes `main.main()`.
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
    "search_query": "general support",
    "product_area_hint": "general",
    "confidence": 0.9,
    "reasoning": "Automated test classification",
}

MOCK_RESPONSE = {
    "response": "This is an automated reply for testing purposes.",
    "product_area": "general_support",
    "justification": "Mocked response (no external API used).",
    "confidence": 0.9,
}


def make_mock_llm(classifier_data: dict, responder_data: dict):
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


def main():
    # Create a single mock client that will be reused for sequential LLM calls
    mock_client = make_mock_llm(MOCK_CLASSIFICATION, MOCK_RESPONSE)
    llm_client.get_llm_client = lambda: mock_client

    # Delegate to the normal CLI entrypoint
    from main import main as sentinel_main

    # Pass through any CLI args
    return sentinel_main()


if __name__ == "__main__":
    sys.exit(main())
