"""
Tests for corpus/loader.py.
All tests use real files from data/ — no mocking needed for the loader.
Tests must pass even if ANTHROPIC_API_KEY is not set.
"""
from __future__ import annotations

import pytest
from pathlib import Path

from corpus.loader import (
    Doc,
    _infer_domain,
    _infer_product_area,
    load_corpus,
    load_doc,
)

DATA_DIR = Path(__file__).parent.parent.parent / "data"


# ---------------------------------------------------------------------------
# Integration tests against real corpus (skipped if data/ missing)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not DATA_DIR.exists(), reason="data/ directory not found")
class TestLoadCorpus:
    def test_returns_list_of_docs(self):
        docs = load_corpus(DATA_DIR)
        assert isinstance(docs, list)
        assert len(docs) > 0

    def test_all_items_are_doc_instances(self):
        docs = load_corpus(DATA_DIR)
        assert all(isinstance(d, Doc) for d in docs)

    def test_no_index_md_files_included(self):
        docs = load_corpus(DATA_DIR)
        assert all("index.md" not in d.doc_id for d in docs)

    def test_domain_coverage(self):
        docs = load_corpus(DATA_DIR)
        domains = {d.domain for d in docs}
        assert "hackerrank" in domains
        assert "claude" in domains
        assert "visa" in domains

    def test_hackerrank_doc_count_reasonable(self):
        docs = load_corpus(DATA_DIR)
        hr_docs = [d for d in docs if d.domain == "hackerrank"]
        assert len(hr_docs) > 400  # We know there are 438

    def test_all_docs_have_non_empty_content(self):
        docs = load_corpus(DATA_DIR)
        empty_content = [d.doc_id for d in docs if not d.content.strip()]
        assert len(empty_content) == 0, f"Docs with empty content: {empty_content[:5]}"

    def test_all_docs_have_titles(self):
        docs = load_corpus(DATA_DIR)
        assert all(d.title for d in docs)

    def test_docs_sorted_by_doc_id(self):
        docs = load_corpus(DATA_DIR)
        doc_ids = [d.doc_id for d in docs]
        assert doc_ids == sorted(doc_ids)

    def test_source_url_is_string(self):
        docs = load_corpus(DATA_DIR)
        assert all(isinstance(d.source_url, str) for d in docs)

    def test_breadcrumbs_is_list(self):
        docs = load_corpus(DATA_DIR)
        assert all(isinstance(d.breadcrumbs, list) for d in docs)

    def test_hackerrank_docs_have_product_areas(self):
        docs = load_corpus(DATA_DIR)
        hr_docs = [d for d in docs if d.domain == "hackerrank"]
        # Most HackerRank docs live in a sub-folder — product_area != "hackerrank"
        with_area = [d for d in hr_docs if d.product_area != "hackerrank"]
        assert len(with_area) > 0


# ---------------------------------------------------------------------------
# Unit tests for _infer_domain (no disk access)
# ---------------------------------------------------------------------------

class TestInferDomain:
    def test_hackerrank_path(self):
        p = Path("/some/root/data/hackerrank/screen/test.md")
        assert _infer_domain(p) == "hackerrank"

    def test_claude_path(self):
        p = Path("/some/root/data/claude/pro-plan/test.md")
        assert _infer_domain(p) == "claude"

    def test_visa_path(self):
        p = Path("/some/root/data/visa/support/consumer/test.md")
        assert _infer_domain(p) == "visa"

    def test_unknown_path(self):
        p = Path("/some/root/data/other/test.md")
        assert _infer_domain(p) == "unknown"

    def test_case_insensitive_match(self):
        # Parts comparison is lowercase-normalised
        p = Path("/root/HackerRank/screen/test.md")
        assert _infer_domain(p) == "hackerrank"


# ---------------------------------------------------------------------------
# Unit tests for _infer_product_area (no disk access)
# ---------------------------------------------------------------------------

class TestInferProductArea:
    def test_hackerrank_screen(self):
        p = Path("/data/hackerrank/screen/test-integrity/proctoring.md")
        area = _infer_product_area(p, "hackerrank")
        assert area == "screen/test-integrity"

    def test_hackerrank_top_level(self):
        p = Path("/data/hackerrank/proctoring.md")
        area = _infer_product_area(p, "hackerrank")
        assert area == "hackerrank"

    def test_claude_multi_level(self):
        p = Path("/data/claude/pro-and-max-plans/pro-plan/what-is-pro.md")
        area = _infer_product_area(p, "claude")
        assert area == "pro-and-max-plans/pro-plan"

    def test_visa_consumer(self):
        p = Path("/data/visa/support/consumer/travel-support.md")
        area = _infer_product_area(p, "visa")
        assert "consumer" in area

    def test_visa_top_level(self):
        p = Path("/data/visa/support.md")
        area = _infer_product_area(p, "visa")
        assert area == "visa"
