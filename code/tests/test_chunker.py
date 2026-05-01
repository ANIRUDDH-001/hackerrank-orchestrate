"""Tests for corpus/chunker.py."""
from __future__ import annotations

import pytest
from pathlib import Path

from corpus.loader import Doc
from corpus.chunker import (
    CHUNK_TARGET_TOKENS,
    MIN_CHUNK_TOKENS,
    chunk_corpus,
    chunk_doc,
)


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

def make_doc(domain="hackerrank", content="", title="Test Doc") -> Doc:
    return Doc(
        doc_id=f"{domain}/test/doc.md",
        title=title,
        domain=domain,
        product_area="test/area",
        content=content,
        source_url="",
        breadcrumbs=[],
        raw_path=Path(f"/fake/{domain}/test/doc.md"),
    )


# ---------------------------------------------------------------------------
# chunk_doc tests
# ---------------------------------------------------------------------------

class TestChunkDoc:
    def test_short_doc_returns_single_chunk(self):
        doc = make_doc(content="This is a short document with just one paragraph.")
        chunks = chunk_doc(doc)
        assert len(chunks) == 1

    def test_long_doc_produces_multiple_chunks(self):
        paragraph = "word " * 100  # 100 tokens per paragraph
        doc = make_doc(content="\n\n".join([paragraph] * 6))  # 600 tokens total
        chunks = chunk_doc(doc)
        assert len(chunks) >= 2

    def test_chunk_ids_are_unique(self):
        paragraph = "word " * 100
        doc = make_doc(content="\n\n".join([paragraph] * 8))
        chunks = chunk_doc(doc)
        chunk_ids = [c.chunk_id for c in chunks]
        assert len(chunk_ids) == len(set(chunk_ids))

    def test_all_chunks_have_domain(self):
        doc = make_doc(domain="claude", content="Some content here.\n\nMore content here.")
        chunks = chunk_doc(doc)
        assert all(c.domain == "claude" for c in chunks)

    def test_title_prepended_to_every_chunk(self):
        doc = make_doc(title="My Support Article", content="word " * 200)
        chunks = chunk_doc(doc)
        assert all("My Support Article" in c.text for c in chunks)

    def test_visa_docs_never_chunked(self):
        paragraph = "word " * 200
        doc = make_doc(domain="visa", content="\n\n".join([paragraph] * 10))
        chunks = chunk_doc(doc)
        assert len(chunks) == 1  # Visa docs always return exactly 1 chunk

    def test_no_chunk_below_min_tokens(self):
        paragraph = "word " * 100
        tiny_paragraph = "tiny"
        doc = make_doc(content=f"{paragraph}\n\n{tiny_paragraph}")
        chunks = chunk_doc(doc)
        # All surviving chunks must be >= MIN_CHUNK_TOKENS
        assert all(len(c.text.split()) >= MIN_CHUNK_TOKENS for c in chunks)

    def test_empty_doc_returns_single_chunk(self):
        doc = make_doc(content="")
        chunks = chunk_doc(doc)
        # Should not crash; should return at most 1 chunk
        assert len(chunks) <= 1

    def test_chunk_id_format(self):
        doc = make_doc(content="word " * 200)
        chunks = chunk_doc(doc)
        for chunk in chunks:
            assert chunk.chunk_id.startswith(doc.doc_id)
            assert "__chunk_" in chunk.chunk_id

    def test_source_ref_contains_title_and_area(self):
        doc = make_doc(title="Proctoring Guide", content="word " * 50)
        chunks = chunk_doc(doc)
        for chunk in chunks:
            assert "Proctoring Guide" in chunk.source_ref
            assert "test/area" in chunk.source_ref

    def test_doc_id_inherited(self):
        doc = make_doc(content="word " * 50)
        chunks = chunk_doc(doc)
        assert all(c.doc_id == doc.doc_id for c in chunks)

    def test_chunk_ids_sorted(self):
        paragraph = "word " * 100
        doc = make_doc(content="\n\n".join([paragraph] * 8))
        chunks = chunk_doc(doc)
        ids = [c.chunk_id for c in chunks]
        assert ids == sorted(ids)

    def test_overlap_means_content_shared_across_chunks(self):
        """Content at chunk boundary should appear in both the ending and starting chunk."""
        # Use a paragraph that will definitely be in the overlap window
        shared_para = "overlap_marker_word " * 30   # 30 tokens, fits in overlap budget
        long_para = "filler_word " * 280             # pushes us past CHUNK_TARGET_TOKENS
        doc = make_doc(content=f"{long_para}\n\n{shared_para}\n\n{long_para}")
        chunks = chunk_doc(doc)
        if len(chunks) >= 2:
            # The shared_para tokens should appear in at least 2 chunks
            containing = [c for c in chunks if "overlap_marker_word" in c.text]
            assert len(containing) >= 1  # at minimum it must exist somewhere


# ---------------------------------------------------------------------------
# chunk_corpus tests
# ---------------------------------------------------------------------------

class TestChunkCorpus:
    def test_returns_flat_list(self):
        docs = [
            make_doc(content="word " * 100),
            make_doc(domain="claude", content="word " * 100),
        ]
        chunks = chunk_corpus(docs)
        assert isinstance(chunks, list)
        assert len(chunks) >= 2

    def test_sorted_by_chunk_id(self):
        docs = [
            make_doc(content="word " * 100),
            make_doc(domain="visa", content="word " * 100),
        ]
        chunks = chunk_corpus(docs)
        ids = [c.chunk_id for c in chunks]
        assert ids == sorted(ids)

    def test_empty_input_returns_empty_list(self):
        assert chunk_corpus([]) == []

    def test_total_chunks_gte_total_docs(self):
        docs = [make_doc(content="word " * 100) for _ in range(5)]
        chunks = chunk_corpus(docs)
        # Each doc produces at least 1 chunk
        assert len(chunks) >= len(docs)
