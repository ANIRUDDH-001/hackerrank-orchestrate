"""
corpus/index.py — BM25 index over all corpus chunks with disk caching.

Provides CorpusIndex, which wraps rank_bm25.BM25Okapi and supports
domain-filtered search, save/load, and the build_or_load convenience
factory.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import NamedTuple

from rank_bm25 import BM25Okapi

from corpus.chunker import Chunk, chunk_corpus
from corpus.loader import Domain, load_corpus

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path(".sentinel_index_cache")
INDEX_FILENAME = "bm25_index.pkl"
CHUNKS_FILENAME = "chunks.pkl"


class SearchResult(NamedTuple):
    chunk: Chunk
    score: float   # Raw BM25 score (not normalised)
    rank: int      # 1-based rank in the result list


class CorpusIndex:
    """
    BM25 index over all corpus chunks.
    Supports domain-filtered search and disk caching for speed.
    """

    def __init__(self, chunks: list[Chunk]) -> None:
        """
        Build the BM25 index from a list of chunks.

        Tokenisation: lowercase, whitespace-split (BM25Okapi handles IDF internally).
        """
        self._chunks = chunks
        self._tokenised = [chunk.text.lower().split() for chunk in chunks]
        self._bm25 = BM25Okapi(self._tokenised)
        logger.info("Built BM25 index over %d chunks", len(chunks))

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        domain: Domain | None = None,
    ) -> list[SearchResult]:
        """
        Search the index for the most relevant chunks.

        Args:
            query:  The search query (should be in English).
            top_k:  Maximum number of results to return.
            domain: If provided, filter results to only this domain.

        Returns:
            List of SearchResult objects sorted by score descending.
            Empty list if no results score above zero.
        """
        query_tokens = query.lower().split()
        scores = self._bm25.get_scores(query_tokens)

        # Build (score, chunk) pairs
        pairs: list[tuple[float, Chunk]] = list(zip(scores, self._chunks))

        # Apply domain filter
        if domain is not None:
            pairs = [(s, c) for s, c in pairs if c.domain == domain]

        # Sort descending by score
        pairs.sort(key=lambda x: x[0], reverse=True)

        # Take top-k
        top_pairs = pairs[:top_k]

        # If all scores are zero, return empty
        if not top_pairs or top_pairs[0][0] == 0.0:
            return []

        return [
            SearchResult(chunk=c, score=float(s), rank=i + 1)
            for i, (s, c) in enumerate(top_pairs)
        ]

    def search_multi_domain(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """
        Search without domain restriction. Returns the top_k results across all domains.
        """
        return self.search(query, top_k=top_k, domain=None)

    def top_score(self, query: str, domain: Domain | None = None) -> float:
        """Return the highest BM25 score for this query, or 0.0 if no results."""
        results = self.search(query, top_k=1, domain=domain)
        return results[0].score if results else 0.0

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, cache_dir: Path = DEFAULT_CACHE_DIR) -> None:
        """Serialize the index and chunks to disk for fast reloading."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        with open(cache_dir / INDEX_FILENAME, "wb") as f:
            pickle.dump(self._bm25, f)
        with open(cache_dir / CHUNKS_FILENAME, "wb") as f:
            pickle.dump(self._chunks, f)
        logger.info("Saved index to %s", cache_dir)

    @classmethod
    def load(cls, cache_dir: Path = DEFAULT_CACHE_DIR) -> CorpusIndex:
        """
        Load a previously saved index from disk.

        Raises:
            FileNotFoundError: If cache files are missing.
        """
        index_path = cache_dir / INDEX_FILENAME
        chunks_path = cache_dir / CHUNKS_FILENAME
        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(f"No cached index found in {cache_dir}")
        with open(index_path, "rb") as f:
            bm25 = pickle.load(f)
        with open(chunks_path, "rb") as f:
            chunks = pickle.load(f)
        instance = cls.__new__(cls)
        instance._chunks = chunks
        instance._tokenised = [c.text.lower().split() for c in chunks]
        instance._bm25 = bm25
        logger.info("Loaded cached index from %s (%d chunks)", cache_dir, len(chunks))
        return instance

    @classmethod
    def build_or_load(
        cls,
        data_dir: Path,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        force_rebuild: bool = False,
    ) -> CorpusIndex:
        """
        Load index from cache if available, otherwise build from scratch and save.

        Args:
            data_dir:      Path to the data/ directory.
            cache_dir:     Where to store / look for the cached index.
            force_rebuild: If True, always rebuild even if cache exists.

        Returns:
            A fully initialised CorpusIndex.
        """
        if not force_rebuild:
            try:
                return cls.load(cache_dir)
            except FileNotFoundError:
                logger.info("No cache found, building index from corpus...")

        docs = load_corpus(data_dir)
        chunks = chunk_corpus(docs)
        index = cls(chunks)
        index.save(cache_dir)
        return index
