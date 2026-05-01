"""
corpus/loader.py — Document loading and parsing for the HackerRank Orchestrate corpus.

Parses every .md file under data/ into structured Doc objects, performing
frontmatter extraction, domain inference, and markdown stripping.
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import frontmatter
import yaml

logger = logging.getLogger(__name__)

Domain = Literal["hackerrank", "claude", "visa", "unknown"]


@dataclass
class Doc:
    """A parsed support document from the corpus."""

    doc_id: str          # Relative path from data/ root, e.g. "hackerrank/screen/quick-start.md"
    title: str           # From frontmatter 'title' field, or inferred from first H1
    domain: Domain       # Which product ecosystem this doc belongs to
    product_area: str    # Subdirectory path under domain, e.g. "screen/getting-started"
    content: str         # Full text content with markdown stripped (but structure preserved)
    source_url: str      # From frontmatter 'source_url' if present, else empty string
    breadcrumbs: list[str]  # From frontmatter 'breadcrumbs' if present, else []
    raw_path: Path       # Absolute path on disk


@dataclass
class Chunk:
    """A sub-document chunk ready for BM25 indexing."""

    chunk_id: str        # "{doc_id}__chunk_{n}"
    doc_id: str          # Parent doc_id
    domain: Domain       # Inherited from parent Doc
    product_area: str    # Inherited from parent Doc
    title: str           # Parent doc title (used in BM25 scoring)
    text: str            # The actual chunk text (used for BM25 tokenisation)
    source_ref: str      # Human-readable citation: "title (product_area)"


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _infer_domain(path: Path) -> Domain:
    """
    Determine which domain a file belongs to based on its path components.

    Searches from the deepest ancestor up so that the domain folder closest
    to the file wins.  This avoids false-positive matches on repo/machine
    directory names (e.g. a Windows workspace called 'hackerrank').
    """
    _DOMAIN_NAMES: tuple[str, ...] = ("visa", "claude", "hackerrank")
    # Walk parts from right (leaf) to left (root), skip the filename itself
    for part in reversed(path.parts[:-1]):
        low = part.lower()
        if low in _DOMAIN_NAMES:
            return low  # type: ignore[return-value]
    return "unknown"


def _infer_product_area(path: Path, domain: Domain) -> str:
    """
    Extract the product sub-area from the file path.

    Returns the directory path *between* the domain folder and the filename,
    joined with forward slashes.  If the file is directly inside the domain
    folder (no subdirectory), returns the domain name itself.
    """
    # Find the domain folder in the parts and strip up to (and including) it.
    parts = list(path.parts)
    try:
        domain_idx = next(
            i for i, p in enumerate(parts) if p.lower() == domain
        )
    except StopIteration:
        # Fallback: return domain name
        return domain

    # Parts between the domain folder and the filename (exclusive of both)
    sub_parts = parts[domain_idx + 1 : -1]  # -1 drops the filename
    if not sub_parts:
        return domain
    return "/".join(sub_parts)


def _extract_title(metadata: dict, content: str, path: Path | None = None) -> str:
    """
    Return the best available title, in priority order:
      1. frontmatter 'title' field (non-empty string)
      2. First markdown H1 heading found in the body content
      3. Stem of the filename
    """
    fm_title = metadata.get("title", "")
    if isinstance(fm_title, str) and fm_title.strip():
        return fm_title.strip()

    # Search for first H1 in the raw body
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()

    # Fall back to filename stem
    if path is not None:
        return path.stem
    return "untitled"


def _strip_markdown(text: str) -> str:
    """
    Simplify markdown for BM25 tokenisation while preserving document structure.

    Operations (in order):
    - Remove frontmatter block (already handled by python-frontmatter before calling)
    - Remove image syntax  ![alt](url)  → remove entirely
    - Remove link syntax   [text](url)  → keep text
    - Remove inline code backtick pairs  `code`  → keep code text
    - Remove fenced code block fence markers (``` / ~~~) — keep content
    - Strip heading markers (# ## etc.) — keep words
    - Strip bullet markers (- / * at line start) — keep words
    - Collapse multiple blank lines to one
    - Strip leading/trailing whitespace
    """
    # Remove image syntax
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)

    # Remove link syntax — keep display text
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)

    # Remove inline code backticks (pairs), keep inner text
    text = re.sub(r"`([^`]*)`", r"\1", text)

    # Remove fenced code block markers (``` or ~~~, optional language tag)
    text = re.sub(r"^```[^\n]*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^~~~[^\n]*$", "", text, flags=re.MULTILINE)

    # Strip heading markers (# ## ### etc.) — preserve heading text
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)

    # Strip bullet/list markers at line start (- or * followed by space)
    text = re.sub(r"^\s*[-*]\s+", "", text, flags=re.MULTILINE)

    # Collapse 3+ consecutive blank lines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_doc(path: Path, data_root: Path) -> Doc | None:
    """
    Parse a single .md file into a Doc object.

    Returns None for index.md files (navigation pages) or files that fail
    to parse.

    Args:
        path:      Absolute path to the .md file.
        data_root: Absolute path to the data/ root directory.

    Returns:
        A populated Doc, or None if the file should be skipped / cannot parse.
    """
    if path.name == "index.md":
        return None

    try:
        raw_bytes = path.read_bytes()
        text = raw_bytes.decode("utf-8", errors="replace")
        post = frontmatter.loads(text)
        metadata: dict = post.metadata  # type: ignore[assignment]
        body: str = post.content
    except yaml.YAMLError as exc:
        logger.warning("YAML error in %s: %s", path, exc)
        return None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to parse %s: %s", path, exc)
        return None

    domain = _infer_domain(path)
    product_area = _infer_product_area(path, domain)
    title = _extract_title(metadata, body, path)
    clean_content = _strip_markdown(body)

    # Build doc_id: relative path from data_root, always forward-slashes
    try:
        rel = path.relative_to(data_root)
    except ValueError:
        rel = path
    doc_id = str(rel).replace("\\", "/")

    source_url = metadata.get("source_url", "") or ""
    breadcrumbs = metadata.get("breadcrumbs", []) or []
    if not isinstance(breadcrumbs, list):
        breadcrumbs = []

    return Doc(
        doc_id=doc_id,
        title=title,
        domain=domain,
        product_area=product_area,
        content=clean_content,
        source_url=str(source_url),
        breadcrumbs=[str(b) for b in breadcrumbs],
        raw_path=path,
    )


def load_corpus(data_dir: Path) -> list[Doc]:
    """
    Walk data_dir recursively, parse every .md file (except index.md files),
    and return a list of Doc objects.

    Args:
        data_dir: Absolute path to the data/ directory.

    Returns:
        List of Doc objects, sorted by doc_id for determinism.

    Raises:
        FileNotFoundError: If data_dir does not exist.
    """
    if not data_dir.exists():
        raise FileNotFoundError(
            f"data/ directory not found: {data_dir}. "
            "Make sure you are running from the repo root."
        )

    docs: list[Doc] = []
    for md_path in data_dir.rglob("*.md"):
        doc = load_doc(md_path, data_dir)
        if doc is not None:
            docs.append(doc)

    docs.sort(key=lambda d: d.doc_id)

    domain_counts = Counter(doc.domain for doc in docs)
    logger.info("Loaded %d docs from %s", len(docs), data_dir)
    logger.info("Domain breakdown: %s", dict(domain_counts))

    return docs
