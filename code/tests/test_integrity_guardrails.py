from __future__ import annotations

from pathlib import Path


REPO_CODE_DIR = Path(__file__).parent.parent
PRODUCTION_FILES = [
    path
    for path in REPO_CODE_DIR.rglob("*.py")
    if "tests" not in path.parts and path.name != "__init__.py"
]


def test_no_handcrafted_ticket_tables_in_production_code():
    suspicious = []
    for path in PRODUCTION_FILES:
        text = path.read_text(encoding="utf-8")
        if "tickets = [" in text or "decisions = [" in text:
            suspicious.append(path.name)
    assert not suspicious, f"Production files contain handcrafted benchmark tables: {suspicious}"


def test_generate_output_delegates_to_main():
    text = (REPO_CODE_DIR / "generate_output.py").read_text(encoding="utf-8")
    assert "from main import main" in text
    assert "tickets = [" not in text
    assert "decisions = [" not in text


def test_code_readme_is_populated_and_submission_oriented():
    text = (REPO_CODE_DIR / "README.md").read_text(encoding="utf-8")
    assert "python code/main.py" in text
    assert "support_issues/output.csv" in text
    assert "Known Limitations" in text
