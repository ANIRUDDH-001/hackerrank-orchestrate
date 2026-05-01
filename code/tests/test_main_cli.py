from __future__ import annotations

import csv
from pathlib import Path

from main import CANONICAL_INPUT, CANONICAL_OUTPUT, main, parse_args, resolve_input_path
from pipeline import TicketOutput


def test_parse_args_defaults_to_canonical_paths():
    args = parse_args([])
    assert args.input == CANONICAL_INPUT
    assert args.output == CANONICAL_OUTPUT


def test_resolve_input_path_uses_legacy_fallback(tmp_path, monkeypatch):
    canonical = tmp_path / "support_issues" / "support_issues.csv"
    legacy = tmp_path / "support_tickets" / "support_tickets.csv"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("Issue,Subject,Company\nhello,,None\n", encoding="utf-8")

    monkeypatch.setattr("main.CANONICAL_INPUT", canonical)
    monkeypatch.setattr("main.LEGACY_INPUT", legacy)

    resolved = resolve_input_path(canonical)
    assert resolved == legacy


def test_main_writes_output_via_cli_path(tmp_path, monkeypatch):
    input_path = tmp_path / "support_issues.csv"
    output_path = tmp_path / "output.csv"
    input_path.write_text("Issue,Subject,Company\nhello,,None\n", encoding="utf-8")

    monkeypatch.setenv("SENTINEL_LLM_PROVIDER", "offline")

    class DummyIndex:
        pass

    monkeypatch.setattr("corpus.index.CorpusIndex.build_or_load", lambda **kwargs: DummyIndex())

    def fake_process_ticket(ticket, index):
        return TicketOutput(
            issue=ticket.issue,
            subject=ticket.subject,
            company=ticket.company,
            response="reply",
            product_area="unknown",
            status="escalated",
            request_type="invalid",
            justification="Top source: fake/doc.md",
        )

    monkeypatch.setattr("pipeline.process_ticket", fake_process_ticket)

    result = main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--data-dir",
            str(tmp_path),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    assert result == 0
    assert output_path.exists()
    with open(output_path, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["response"] == "reply"
