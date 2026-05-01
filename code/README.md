# SENTINEL Support Triage Agent

## What This Is

`code/main.py` is the canonical production entrypoint for the HackerRank Orchestrate submission. It reads `support_issues/support_issues.csv`, classifies each ticket, retrieves corpus evidence, decides whether to reply or escalate, and writes `support_issues/output.csv`.

The architecture is:

1. classifier
2. router
3. retriever
4. responder
5. response validator
6. CSV writer

## Design Summary

- **Corpus grounding**: every direct reply must be backed by retrieved support documents
- **Escalation first**: risky or weak-evidence cases escalate instead of guessing
- **Deterministic where possible**: temperature stays at `0`; offline fallback is deterministic
- **Reproducible execution**: one canonical CLI path, one canonical output path

## Runtime Modes

Set `SENTINEL_LLM_PROVIDER` to one of:

- `auto` (recommended): use Bedrock if configured, then Anthropic, otherwise deterministic offline fallback
- `bedrock`: require AWS Bedrock credentials
- `anthropic`: require direct Anthropic API credentials
- `offline`: force deterministic non-LLM fallback mode

## Environment Setup

Copy `code/.env.example` to `code/.env` if you want local environment-file loading.

Supported variables:

- `SENTINEL_LLM_PROVIDER`
- `SENTINEL_MODEL`
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_DEFAULT_REGION`
- `ANTHROPIC_API_KEY`
- `SENTINEL_DATA_DIR`
- `SENTINEL_TOP_K`
- `SENTINEL_RETRIEVAL_THRESHOLD`
- `SENTINEL_RESPONSE_VALIDATION_THRESHOLD`

## Install

From the repo root:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r code/requirements.txt
```

## Run

Canonical run:

```bash
python code/main.py
```

Verbose run:

```bash
python code/main.py --verbose
```

Dry run on first three tickets:

```bash
python code/main.py --dry-run
```

Custom paths:

```bash
python code/main.py --input support_issues/support_issues.csv --output support_issues/output.csv
```

Mock-only local CLI test helper:

```bash
python code/run_agent.py --dry-run
```

## Output Contract

The canonical output file is:

```text
support_issues/output.csv
```

The output columns are:

- `issue`
- `subject`
- `company`
- `response`
- `product_area`
- `status`
- `request_type`
- `justification`

## Why This Design

- **Architecture and approach**: clear separation of classification, routing, retrieval, response generation, and validation
- **Use of provided corpus**: direct replies are grounded in retrieved corpus chunks and validated before acceptance
- **Escalation logic**: security, fraud, identity theft, malicious input, account takeover, low-information, and low-evidence cases escalate
- **Determinism and reproducibility**: canonical paths, temperature `0`, deterministic offline fallback, and a single submission entrypoint
- **Engineering hygiene**: no handcrafted benchmark output path, no submission-bypassing generator, and tests aligned to the real contract

## Known Limitations

- Offline fallback mode is safer than it is eloquent; it prioritizes grounded extraction and escalation over polished language
- BM25 retrieval is lightweight and fast, but weaker than a strong embedding-based retriever on fuzzy paraphrases
- Live LLM quality depends on the configured provider and credentials

## Submission Checklist

1. Run `pytest`
2. Run `python code/main.py`
3. Inspect `support_issues/output.csv`
4. Upload the `code/` zip, `support_issues/output.csv`, and the shared `log.txt`
