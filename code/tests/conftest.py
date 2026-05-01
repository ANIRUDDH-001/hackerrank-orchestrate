"""
conftest.py — Pytest configuration for the HackerRank Orchestrate test suite.

Adds the code/ directory to sys.path so that `from corpus.loader import ...`
and similar absolute imports work without installation.
"""
import os
import sys
from pathlib import Path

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
