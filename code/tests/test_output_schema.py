"""
Validates output.csv schema compliance.
Run AFTER the agent has been executed against support_tickets.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

OUTPUT_PATH = Path(__file__).parent.parent.parent / "support_tickets" / "output.csv"
REQUIRED_COLUMNS = {
    "issue",
    "subject",
    "company",
    "response",
    "product_area",
    "status",
    "request_type",
    "justification",
}
VALID_STATUSES = {"replied", "escalated"}
VALID_REQUEST_TYPES = {"product_issue", "feature_request", "bug", "invalid"}


@pytest.mark.skipif(not OUTPUT_PATH.exists(), reason="output.csv not yet generated")
class TestOutputSchema:
    def setup_method(self):
        with open(OUTPUT_PATH, encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.columns = {k.lower() for k in self.rows[0].keys()} if self.rows else set()

    def test_has_all_required_columns(self):
        missing = REQUIRED_COLUMNS - self.columns
        assert not missing, f"Missing columns: {missing}"

    def test_status_values_valid(self):
        invalid = [r["status"] for r in self.rows if r["status"] not in VALID_STATUSES]
        assert not invalid, f"Invalid status values: {invalid[:5]}"

    def test_request_type_values_valid(self):
        invalid = [
            r["request_type"] for r in self.rows if r["request_type"] not in VALID_REQUEST_TYPES
        ]
        assert not invalid, f"Invalid request_type values: {invalid[:5]}"

    def test_no_empty_responses(self):
        empty = [i for i, r in enumerate(self.rows) if not r["response"].strip()]
        assert not empty, f"Rows with empty response: {empty}"

    def test_no_empty_justifications(self):
        empty = [i for i, r in enumerate(self.rows) if not r["justification"].strip()]
        assert not empty, f"Rows with empty justification: {empty}"

    def test_row_count_matches_input(self):
        input_path = OUTPUT_PATH.parent / "support_tickets.csv"
        if input_path.exists():
            with open(input_path) as f:
                input_count = sum(1 for _ in csv.DictReader(f))
            assert len(self.rows) == input_count, (
                f"Output has {len(self.rows)} rows but input has {input_count}"
            )

    def test_all_escalated_have_no_empty_responses(self):
        """Escalated tickets must have canned responses, not empty strings."""
        escalated_empty = [
            i
            for i, r in enumerate(self.rows)
            if r["status"] == "escalated" and not r["response"].strip()
        ]
        assert not escalated_empty, f"Escalated rows with empty response: {escalated_empty}"
