"""
conftest.py — Pytest configuration for the HackerRank Orchestrate test suite.

Adds the code/ directory to sys.path so that `from corpus.loader import ...`
and similar absolute imports work without installation.
"""
import sys
from pathlib import Path

# code/ is the parent of the tests/ directory
CODE_DIR = Path(__file__).parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
