#!/usr/bin/env python3
"""
SENTINEL - Multi-Domain Support Triage Agent

Canonical evaluator contract:
    python code/main.py

Legacy compatibility:
    If support_issues/support_issues.csv is missing but support_tickets/support_tickets.csv
    exists, the CLI will read the legacy input with a warning.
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

load_dotenv(Path(__file__).parent / ".env")


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("anthropic").setLevel(logging.WARNING)
    logging.getLogger("botocore").setLevel(logging.WARNING)
    logging.getLogger("boto3").setLevel(logging.WARNING)


CODE_DIR = Path(__file__).parent
REPO_ROOT = CODE_DIR.parent
DEFAULT_DATA_DIR = Path(os.environ.get("SENTINEL_DATA_DIR", str(REPO_ROOT / "data")))
CANONICAL_INPUT = REPO_ROOT / "support_issues" / "support_issues.csv"
CANONICAL_OUTPUT = REPO_ROOT / "support_issues" / "output.csv"
LEGACY_INPUT = REPO_ROOT / "support_tickets" / "support_tickets.csv"
DEFAULT_CACHE_DIR = CODE_DIR / ".sentinel_index_cache"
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SENTINEL: Multi-domain support triage agent")
    parser.add_argument(
        "--input",
        type=Path,
        default=CANONICAL_INPUT,
        help="Path to input CSV (default: support_issues/support_issues.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=CANONICAL_OUTPUT,
        help="Path for output CSV (default: support_issues/output.csv)",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Path to corpus data/")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Path for BM25 index cache",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Force rebuild BM25 index instead of using cache",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable DEBUG logging")
    parser.add_argument("--dry-run", action="store_true", help="Process the first 3 tickets only")
    return parser.parse_args(argv)


def resolve_input_path(path: Path) -> Path:
    """Resolve canonical input, with temporary legacy fallback only."""
    if path.exists():
        return path

    if path == CANONICAL_INPUT and LEGACY_INPUT.exists():
        logging.getLogger(__name__).warning(
            "Canonical input %s is missing; falling back to legacy input %s.",
            CANONICAL_INPUT,
            LEGACY_INPUT,
        )
        return LEGACY_INPUT

    print(f"ERROR: Input file not found: {path}", file=sys.stderr)
    sys.exit(1)


def load_input_csv(path: Path) -> list[dict[str, str]]:
    path = resolve_input_path(path)
    tickets: list[dict[str, str]] = []
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            print("ERROR: Input CSV has no headers", file=sys.stderr)
            sys.exit(1)

        for row in reader:
            normalized = {key.strip().lower(): (value or "").strip() for key, value in row.items()}
            tickets.append(
                {
                    "issue": normalized.get("issue", ""),
                    "subject": normalized.get("subject", ""),
                    "company": normalized.get("company", "None") or "None",
                }
            )
    return tickets


def write_output_csv(outputs: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for output in outputs:
            writer.writerow(
                {
                    "issue": output.issue,
                    "subject": output.subject,
                    "company": output.company,
                    "response": output.response,
                    "product_area": output.product_area,
                    "status": output.status,
                    "request_type": output.request_type,
                    "justification": output.justification,
                }
            )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _setup_logging(args.verbose)

    from agent.llm_client import get_model_name, resolve_provider_mode, should_use_live_llm
    from corpus.index import CorpusIndex
    from pipeline import TicketInput, process_ticket

    provider_mode = resolve_provider_mode()
    live_mode = should_use_live_llm()

    print("=" * 60)
    print(" SENTINEL - Multi-Domain Support Triage Agent")
    print(f" Provider mode: {provider_mode.upper()} ({'live' if live_mode else 'offline'})")
    print(f" Model:         {get_model_name()}")
    print(f" Input:         {args.input}")
    print(f" Output:        {args.output}")
    print("=" * 60)

    print("\n[1/3] Loading corpus index...")
    start = time.time()
    index = CorpusIndex.build_or_load(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        force_rebuild=args.rebuild_index,
    )
    print(f"      Index ready ({time.time() - start:.1f}s)")

    print("\n[2/3] Reading input tickets...")
    raw_tickets = load_input_csv(args.input)
    if args.dry_run:
        raw_tickets = raw_tickets[:3]
        print(f"      DRY RUN: processing first {len(raw_tickets)} tickets")
    else:
        print(f"      Found {len(raw_tickets)} tickets")

    print(f"\n[3/3] Processing {len(raw_tickets)} tickets...")
    outputs = []
    stats = {"replied": 0, "escalated": 0}

    with tqdm(
        total=len(raw_tickets),
        desc="Triaging",
        unit="ticket",
        bar_format="{l_bar}{bar}| {n}/{total} [{elapsed}<{remaining}]",
    ) as progress:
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
                    f"[{result.status.upper()}] {ticket.issue[:70]!r}\n"
                    f"  -> {result.product_area} | {result.request_type}\n"
                    f"  -> {result.response[:120]!r}"
                )

            progress.update(1)
            progress.set_postfix(replied=stats["replied"], escalated=stats["escalated"])

    write_output_csv(outputs, args.output)

    total = len(outputs) or 1
    print(f"\n{'=' * 60}")
    print(f" Done! Processed {len(outputs)} tickets in {time.time() - start:.1f}s")
    print(f" Replied:   {stats['replied']:3d} ({stats['replied'] / total * 100:.0f}%)")
    print(f" Escalated: {stats['escalated']:3d} ({stats['escalated'] / total * 100:.0f}%)")
    print(f" Output:    {args.output}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
