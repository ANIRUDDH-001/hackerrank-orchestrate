"""
Validate support_issues/output.csv schema and lightweight provenance.

Run after the agent has been executed against support_issues/support_issues.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

OUTPUT_PATH = Path(__file__).parent.parent.parent / "support_issues" / "output.csv"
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
        with open(OUTPUT_PATH, encoding="utf-8") as handle:
            self.rows = list(csv.DictReader(handle))
        self.columns = {key.lower() for key in self.rows[0].keys()} if self.rows else set()

    def test_has_all_required_columns(self):
        missing = REQUIRED_COLUMNS - self.columns
        assert not missing, f"Missing columns: {missing}"

    def test_status_values_valid(self):
        invalid = [row["status"] for row in self.rows if row["status"] not in VALID_STATUSES]
        assert not invalid, f"Invalid status values: {invalid[:5]}"

    def test_request_type_values_valid(self):
        invalid = [row["request_type"] for row in self.rows if row["request_type"] not in VALID_REQUEST_TYPES]
        assert not invalid, f"Invalid request_type values: {invalid[:5]}"

    def test_no_empty_responses(self):
        empty = [index for index, row in enumerate(self.rows) if not row["response"].strip()]
        assert not empty, f"Rows with empty response: {empty}"

    def test_no_empty_justifications(self):
        empty = [index for index, row in enumerate(self.rows) if not row["justification"].strip()]
        assert not empty, f"Rows with empty justification: {empty}"

    def test_row_count_matches_input(self):
        input_path = OUTPUT_PATH.parent / "support_issues.csv"
        if input_path.exists():
            with open(input_path, encoding="utf-8") as handle:
                input_count = sum(1 for _ in csv.DictReader(handle))
            assert len(self.rows) == input_count, (
                f"Output has {len(self.rows)} rows but input has {input_count}"
            )

    def test_all_escalated_have_responses(self):
        empty = [
            index
            for index, row in enumerate(self.rows)
            if row["status"] == "escalated" and not row["response"].strip()
        ]
        assert not empty, f"Escalated rows with empty response: {empty}"

    def test_justification_contains_traceability(self):
        bad_rows = []
        for index, row in enumerate(self.rows):
            justification = row["justification"]
            if "Top source:" not in justification and "Pipeline error:" not in justification:
                bad_rows.append(index)
        assert not bad_rows, f"Rows missing source traceability: {bad_rows[:5]}"
