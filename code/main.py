#!/usr/bin/env python3
"""
SENTINEL — Multi-Domain Support Triage Agent
HackerRank Orchestrate Hackathon (May 1–2, 2026)

Usage:
        python main.py                           # Run on default support_tickets.csv
        python main.py --verbose                 # Show per-ticket reasoning
        python main.py --rebuild-index           # Force rebuild BM25 index from corpus
        python main.py --input PATH --output PATH  # Custom CSV paths
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

# ── Load .env before anything else touches os.environ ───────────────────────
load_dotenv(Path(__file__).parent / ".env")


# Configure logging
def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    # Suppress overly verbose third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("anthropic").setLevel(logging.WARNING)
    logging.getLogger("botocore").setLevel(logging.WARNING)
    logging.getLogger("boto3").setLevel(logging.WARNING)


# ── Path defaults ───────────────────────────────────────────────────────────
CODE_DIR = Path(__file__).parent
REPO_ROOT = CODE_DIR.parent
DEFAULT_DATA_DIR = Path(os.environ.get("SENTINEL_DATA_DIR", str(REPO_ROOT / "data")))
DEFAULT_INPUT = REPO_ROOT / "support_tickets" / "support_tickets.csv"
DEFAULT_OUTPUT = REPO_ROOT / "support_tickets" / "output.csv"
DEFAULT_CACHE_DIR = CODE_DIR / ".sentinel_index_cache"

# ── CSV field names ───────────────────────────────────────────────────────────
INPUT_FIELDS = ["Issue", "Subject", "Company"]
OUTPUT_FIELDS = [
    "issue",
    "subject",
    "company",
    "response",
    "product_area",
    "status",
    "request_type",
    "justification",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SENTINEL: Multi-domain support triage agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to input CSV (default: support_tickets/support_tickets.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path for output CSV (default: support_tickets/output.csv)",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Path to corpus data/ directory"
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Path for BM25 index cache"
    )
    parser.add_argument(
        "--rebuild-index", action="store_true", help="Force rebuild BM25 index (ignore cache)"
    )
    parser.add_argument("--verbose", action="store_true", help="Enable DEBUG logging")
    parser.add_argument(
        "--dry-run", action="store_true", help="Process first 3 tickets only (for testing)"
    )
    return parser.parse_args()


def load_input_csv(path: Path) -> list[dict]:
    """Read input CSV and return list of dicts with normalised keys."""
    if not path.exists():
        print(f"ERROR: Input file not found: {path}", file=sys.stderr)
        sys.exit(1)

    tickets = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            print("ERROR: Input CSV has no headers", file=sys.stderr)
            sys.exit(1)

        for row in reader:
            normalised = {k.strip().lower(): (v or "").strip() for k, v in row.items()}
            tickets.append(
                {
                    "issue": normalised.get("issue", ""),
                    "subject": normalised.get("subject", ""),
                    "company": normalised.get("company", "None"),
                }
            )
    return tickets


def write_output_csv(outputs: list, path: Path) -> None:
    """Write output CSV with the required 8 columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for out in outputs:
            writer.writerow(
                {
                    "issue": out.issue,
                    "subject": out.subject,
                    "company": out.company,
                    "response": out.response,
                    "product_area": out.product_area,
                    "status": out.status,
                    "request_type": out.request_type,
                    "justification": out.justification,
                }
            )


def main() -> int:
    args = parse_args()
    _setup_logging(args.verbose)

    # ── Validate environment ─────────────────────────────────────────────────
    provider = os.environ.get("SENTINEL_LLM_PROVIDER", "anthropic").lower()
    if provider == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "ERROR: ANTHROPIC_API_KEY not set.\n"
            "Set it in code/.env or use SENTINEL_LLM_PROVIDER=bedrock with AWS credentials.\n"
            "See API_SETUP_GUIDE.md for instructions.",
            file=sys.stderr,
        )
        return 1
    if provider == "bedrock" and not os.environ.get("AWS_ACCESS_KEY_ID"):
        print(
            "ERROR: AWS_ACCESS_KEY_ID not set for Bedrock.\n"
            "See API_SETUP_GUIDE.md for Bedrock setup instructions.",
            file=sys.stderr,
        )
        return 1

    # ── Print banner ─────────────────────────────────────────────────────────
    print("=" * 60)
    print(" SENTINEL — Multi-Domain Support Triage Agent")
    print(f" Provider: {provider.upper()}")
    print(f" Model:    {os.environ.get('SENTINEL_MODEL', 'default')}")
    print(f" Input:    {args.input}")
    print(f" Output:   {args.output}")
    print("=" * 60)

    # ── Build or load BM25 index ─────────────────────────────────────────────
    print("\n[1/3] Loading corpus index...")
    t0 = time.time()

    from corpus.index import CorpusIndex

    index = CorpusIndex.build_or_load(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        force_rebuild=args.rebuild_index,
    )
    print(f"      Index ready ({time.time() - t0:.1f}s)")

    # ── Read input tickets ───────────────────────────────────────────────────
    print("\n[2/3] Reading input tickets...")
    raw_tickets = load_input_csv(args.input)

    if args.dry_run:
        raw_tickets = raw_tickets[:3]
        print(f"      DRY RUN: processing first 3 of {len(raw_tickets)} tickets")
    else:
        print(f"      Found {len(raw_tickets)} tickets")

    # ── Process each ticket ─────────────────────────────────────────────────-
    print(f"\n[3/3] Processing {len(raw_tickets)} tickets...")

    from pipeline import TicketInput, process_ticket

    outputs = []
    stats = {"replied": 0, "escalated": 0, "errors": 0}

    with tqdm(
        total=len(raw_tickets),
        desc="Triaging",
        unit="ticket",
        bar_format="{l_bar}{bar}| {n}/{total} [{elapsed}<{remaining}]",
    ) as pbar:
        for raw in raw_tickets:
            ticket = TicketInput(
                issue=raw["issue"],
                subject=raw["subject"],
                company=raw["company"],
            )
            result = process_ticket(ticket, index)
            outputs.append(result)
            stats[result.status] = stats.get(result.status, 0) + 1

            if args.verbose:
                tqdm.write(
                    f"\n  [{result.status.upper()}] {ticket.issue[:70]!r}\n"
                    f"  → {result.product_area} | {result.request_type}\n"
                    f"  → {result.response[:100]!r}"
                )

            pbar.update(1)
            pbar.set_postfix(replied=stats["replied"], escalated=stats["escalated"])

    # ── Write output CSV ─────────────────────────────────────────────────────
    write_output_csv(outputs, args.output)

    # ── Final summary ────────────────────────────────────────────────────────
    total = len(outputs)
    print(f"\n{'=' * 60}")
    print(f" Done! Processed {total} tickets in {time.time() - t0:.1f}s")
    print(f" Replied:   {stats['replied']:3d} ({stats['replied'] / total * 100:.0f}%)")
    print(f" Escalated: {stats['escalated']:3d} ({stats['escalated'] / total * 100:.0f}%)")
    print(f" Output:    {args.output}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
