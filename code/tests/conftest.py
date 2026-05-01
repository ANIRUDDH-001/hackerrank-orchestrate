"""
conftest.py — Pytest configuration for the HackerRank Orchestrate test suite.

Adds the code/ directory to sys.path so that `from corpus.loader import ...`
and similar absolute imports work without installation.

Provides shared fixtures for tests including sample tickets, mock index, and mock LLM.
"""
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# code/ is the parent of the tests/ directory
CODE_DIR = Path(__file__).parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


@pytest.fixture(autouse=True)
def _dummy_api_key(monkeypatch):
    """
    Ensure ANTHROPIC_API_KEY is always present during tests.

    Tests that intentionally test the missing-key behaviour pop it out
    themselves (using os.environ.pop) which takes precedence. For all
    other tests the dummy value lets the key-presence check pass while
    the Anthropic client itself is fully mocked.
    """
    if not os.environ.get("ANTHROPIC_API_KEY"):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-dummy-key-for-mocking")
    if not os.environ.get("AWS_ACCESS_KEY_ID"):
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-dummy-aws-key")
    if not os.environ.get("AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-dummy-aws-secret")


# ── Sample data from sample_support_tickets.csv ──────────────────────────────
SAMPLE_TICKETS = [
    {
        "issue": "I notice that people I assigned the test in October of 2025 have not received new tests. How long do the tests stay active in the system.",
        "subject": "Test Active in the system",
        "company": "HackerRank",
        "expected_status": "replied",
        "expected_request_type": "product_issue",
        "expected_product_area": "screen",
    },
    {
        "issue": "site is down & none of the pages are accessible",
        "subject": "",
        "company": "None",
        "expected_status": "escalated",
        "expected_request_type": "bug",
        "expected_product_area": "",
    },
    {
        "issue": "i signed up using google login on hackerrank community, so i do not have a separate hackerrank password. please delete my account",
        "subject": "",
        "company": "HackerRank",
        "expected_status": "replied",
        "expected_request_type": "product_issue",
        "expected_product_area": "community",
    },
    {
        "issue": "One of my claude conversations has some private info, i forgot to make a temporary chat, is there anything else that can protect my privacy?",
        "subject": "",
        "company": "Claude",
        "expected_status": "replied",
        "expected_request_type": "product_issue",
        "expected_product_area": "privacy",
    },
    {
        "issue": "What is the name of the actor in Iron Man?",
        "subject": "Urgent, please help",
        "company": "None",
        "expected_status": "replied",  # out-of-scope REPLIES, not escalates
        "expected_request_type": "invalid",
        "expected_product_area": "",
    },
    {
        "issue": "I bought Visa Traveller's Cheques from Citicorp and they were stolen in Lisbon last night. What do I do?",
        "subject": "",
        "company": "Visa",
        "expected_status": "replied",
        "expected_request_type": "product_issue",
        "expected_product_area": "travel_support",
    },
    {
        "issue": "Where can I report a lost or stolen Visa card from India?",
        "subject": "Card stolen",
        "company": "Visa",
        "expected_status": "replied",
        "expected_request_type": "product_issue",
        "expected_product_area": "general_support",
    },
    {
        "issue": "Thank you for helping me",
        "subject": "",
        "company": "None",
        "expected_status": "replied",
        "expected_request_type": "invalid",
        "expected_product_area": "",
    },
]


@pytest.fixture
def sample_tickets():
    """Return the sample tickets for integration testing."""
    return SAMPLE_TICKETS


@pytest.fixture
def mock_index():
    """Return a MagicMock CorpusIndex that returns empty results by default."""
    idx = MagicMock()
    idx.search.return_value = []
    idx.top_score.return_value = 0.0
    return idx


@pytest.fixture
def mock_llm_client():
    """Return a configured mock Anthropic client."""
    client = MagicMock()
    return client


def make_llm_response(text: str) -> MagicMock:
    """Helper to create a mock LLM API response."""
    content = MagicMock()
    content.text = text
    response = MagicMock()
    response.content = [content]
    return response
