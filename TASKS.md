# TASKS.md — `fda-drug-shortage-and-label-lookup`

- [x] **Task 1: Project Scaffold & MCP Schemas (`.actor/`)**
  - Create `.actor/actor.json` (Python 3.11+, Limited permissions for Apify MCP discovery), `.actor/dataset_schema.json`, `.actor/output_schema.json`, and `.actor/key_value_store_schema.json`.
  - Create `.actor/input_schema.json` with agent-friendly flat fields (`drug_query`, `mode`, `shortage_status`, `limit`).
  - Create `pyproject.toml`, `requirements.txt`, `Dockerfile`, `.gitignore`, `.dockerignore`, and shared HTTP/utility scaffolding (`src/utils.py`, `src/sources/base.py`).
- [x] **Task 2: openFDA Drug Shortages & Labeling Connectors (`src/sources/shortages.py`, `src/sources/labels.py`)**
  - Query `https://api.fda.gov/drug/shortages.json` searching across `generic_name`, `brand_name`, `openfda.brand_name`, and `openfda.substance_name` with properly escaped openFDA Lucene syntax.
  - Query `https://api.fda.gov/drug/label.json` concurrently when `mode` is `"both"` or `"labels_only"`, extracting `openfda.brand_name`, `openfda.generic_name`, `openfda.manufacturer_name`, `boxed_warning`, `indications_and_usage`, and `warnings` (truncated cleanly to 600 chars per text field).
  - Handle HTTP `404` gracefully as `status="empty"`, never as an exception.
- [x] **Task 3: Unified Pydantic Models, Ranking & PPE Billing (`src/models.py`, `src/scoring.py`, `src/main.py`)**
  - Define `DrugIntelligenceRecord` (`uid`, `record_type`, `generic_name`, `brand_names`, `manufacturer`, `shortage_status`, `therapeutic_category`, `dosage_form`, `boxed_warning`, `summary`, `updated_date`, `relevance_score`).
  - Rank results with `rapidfuzz` against `drug_query` (prioritizing `"Current"` shortages and boxed warnings), slice to `limit`, push via `Actor.push_data(record.model_dump(), charged_event_name="drug-record")`, stop immediately on `ChargeResult.event_charge_limit_reached`, and persist `RunSummary` to Key-Value Store key `"OUTPUT"`.
- [x] **Task 4: Offline Unit Tests, Live Tests & Docs (`tests/`, `README.md`, `.github/workflows/deploy.yml`)**
  - Write offline fixtures and tests in `tests/` covering shortage status filtering, boxed warning extraction, HTTP 404 empty handling, Lucene query escaping, and `ACTOR_TEST_PAY_PER_EVENT=true` billing verification.
  - Add `@pytest.mark.live` integration test verifying `<4.0s` latency on `"amoxicillin"`.
  - Write MCP-optimized `README.md`, copy `.github/workflows/deploy.yml`, run `pytest -v --cov=src` (`>85%` coverage), and write `RUN_REPORT.md`.
