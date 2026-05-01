"""
corpus/chunker.py — Document chunking for BM25 indexing.

Splits Doc objects into overlapping Chunk objects of approximately
CHUNK_TARGET_TOKENS tokens. Visa docs are never chunked (single chunk).
"""
from __future__ import annotations

import logging

from corpus.loader import Chunk, Doc

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tuneable constants
# ---------------------------------------------------------------------------
CHUNK_TARGET_TOKENS = 300   # Approximate target chunk size in whitespace-split tokens
CHUNK_OVERLAP_TOKENS = 50   # Overlap between consecutive chunks to preserve context
MIN_CHUNK_TOKENS = 30       # Chunks smaller than this are merged with previous or discarded


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _tokenise(text: str) -> list[str]:
    """Simple whitespace tokenisation for counting purposes (not for BM25)."""
    return [t for t in text.split() if t]


def _make_chunk(doc: Doc, n: int, paragraphs: list[str]) -> Chunk:
    """Assemble a Chunk from a list of paragraph strings."""
    chunk_text = f"{doc.title} {doc.product_area} {doc.doc_id} " + " ".join(paragraphs)
    return Chunk(
        chunk_id=f"{doc.doc_id}__chunk_{n}",
        doc_id=doc.doc_id,
        domain=doc.domain,
        product_area=doc.product_area,
        title=doc.title,
        text=chunk_text,
        source_ref=f"{doc.title} ({doc.product_area})",
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def chunk_doc(doc: Doc) -> list[Chunk]:
    """
    Split a Doc into Chunk objects suitable for BM25 indexing.

    Visa docs are never chunked (returned as single chunks due to small corpus
    size).  All other docs are split greedily by paragraph with
    CHUNK_OVERLAP_TOKENS token overlap between adjacent chunks.

    Args:
        doc: The parsed Doc to split.

    Returns:
        List of Chunk objects, sorted by chunk_id.
    """
    # --- Special rule: Visa docs → single chunk ---
    if doc.domain == "visa":
        single = _make_chunk(doc, 0, [doc.content])
        return [single]

    # Split into paragraphs on double-newline; discard empty ones
    paragraphs = [p.strip() for p in doc.content.split("\n\n") if p.strip()]

    if not paragraphs:
        # Empty doc: return one (possibly token-deficient) chunk
        single = _make_chunk(doc, 0, [doc.content])
        return [single] if _tokenise(single.text) else []

    chunks: list[Chunk] = []
    chunk_index = 0
    current_paras: list[str] = []
    current_tokens = 0

    # Keep track of paragraphs from previous chunk for overlap
    overlap_paras: list[str] = []

    for para in paragraphs:
        para_tokens = len(_tokenise(para))

        if current_tokens + para_tokens > CHUNK_TARGET_TOKENS and current_paras:
            # Finalise the current chunk
            chunks.append(_make_chunk(doc, chunk_index, current_paras))
            chunk_index += 1

            # Build overlap: take paragraphs from the tail of current_paras
            # whose combined token count fits within CHUNK_OVERLAP_TOKENS
            overlap_paras = []
            overlap_budget = CHUNK_OVERLAP_TOKENS
            for prev_para in reversed(current_paras):
                ptok = len(_tokenise(prev_para))
                if ptok <= overlap_budget:
                    overlap_paras.insert(0, prev_para)
                    overlap_budget -= ptok
                else:
                    break

            # Start new chunk with overlap
            current_paras = overlap_paras + [para]
            current_tokens = sum(len(_tokenise(p)) for p in current_paras)
        else:
            current_paras.append(para)
            current_tokens += para_tokens

    # Flush the last group
    if current_paras:
        chunks.append(_make_chunk(doc, chunk_index, current_paras))

    # Filter chunks below MIN_CHUNK_TOKENS
    filtered = [c for c in chunks if len(_tokenise(c.text)) >= MIN_CHUNK_TOKENS]

    # If everything was filtered out, return a single full-content chunk
    if not filtered:
        fallback = _make_chunk(doc, 0, [doc.content])
        return [fallback]

    filtered.sort(key=lambda c: c.chunk_id)
    return filtered


def chunk_corpus(docs: list[Doc]) -> list[Chunk]:
    """
    Chunk all docs in the corpus. Returns all chunks sorted by chunk_id.

    Args:
        docs: List of Doc objects (from load_corpus).

    Returns:
        Flat, sorted list of all Chunk objects.
    """
    all_chunks: list[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_doc(doc))
    all_chunks.sort(key=lambda c: c.chunk_id)
    logger.info("Created %d chunks from %d docs", len(all_chunks), len(docs))
    return all_chunks
