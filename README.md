# FDA Drug Shortage & Label Lookup (`fda-drug-shortage-and-label-lookup`)

**FDA Drug Shortage & Label Lookup** is a real-time, zero-API-key async openFDA intelligence engine that queries official U.S. **FDA Drug Shortages** and **FDA Drug Labeling (SPL)** databases concurrently in under 4 seconds. Built specifically for healthcare, pharmacy, supply-chain, and clinical **Apify MCP** agents, it returns normalized, priority-ranked JSON records highlighting active (`Current`) shortages and FDA **Boxed Warnings** (cleanly truncated to 600 characters per text field to protect LLM context windows), and bills strictly per verified record via Apify Pay-Per-Event (`drug-record`).

---

## Supported openFDA Datasets

Single-endpoint lookups miss either active supply disruptions or critical black-box safety warnings. `fda-drug-shortage-and-label-lookup` queries both official openFDA endpoints in parallel and normalizes them into one strict Pydantic v2 contract:

| Dataset | Record Type | Official Public Endpoint | Fields Queried & Extracted | Key Normalization Handled |
| :--- | :--- | :--- | :--- | :--- |
| **openFDA Drug Shortages** | `SHORTAGE` | `api.fda.gov/drug/shortages.json` | Searches escaped Lucene terms across `generic_name`, `brand_name`, `openfda.brand_name`, and `openfda.substance_name`, with optional `status` filter (`Current`, `Resolved`). | HTTP 404 treated gracefully as `status="empty"`, `MM/DD/YYYY` normalized to ISO `YYYY-MM-DD`, deduplication by `package_ndc` UID, `"Current"` shortages prioritized first. |
| **openFDA Drug Labeling (SPL)** | `LABEL` | `api.fda.gov/drug/label.json` | Searches `openfda.brand_name`, `openfda.generic_name`, and `openfda.substance_name`, sorted by `effective_time:desc`. Extracts `openfda.brand_name`, `openfda.generic_name`, `openfda.manufacturer_name`, `boxed_warning`, `indications_and_usage`, and `warnings` / `warnings_and_cautions`. | Word-boundary truncation to `<= 600` chars per clinical text field so agent context windows never bloat; DailyMed reference links via `set_id`; boxed-warning labels boosted in ranking. |

---

## Input Examples

All input parameters are flat primitives designed for reliable function calling by LLM and MCP agents:

### 1. Combined Shortage & Label Lookup (Default `mode: "both"`)

```json
{
  "drug_query": "amoxicillin",
  "mode": "both",
  "shortage_status": "all",
  "limit": 10
}
```

### 2. Active (`Current`) Drug Shortages Only

```json
{
  "drug_query": "Adderall",
  "mode": "shortages_only",
  "shortage_status": "Current",
  "limit": 10
}
```

### 3. Clinical Labeling & Boxed Warnings Only

```json
{
  "drug_query": "semaglutide",
  "mode": "labels_only",
  "limit": 5
}
```

---

## Normalized Output Schema

Every dataset item conforms strictly to `DrugIntelligenceRecord` (`.actor/dataset_schema.json`), ranked by a composite score combining **`rapidfuzz` query relevance (55%)**, **clinical priority — `"Current"` shortages and boxed warnings (30%)**, and **recency (15%)**:

```json
{
  "uid": "238e9c0f4d1a8b7c",
  "record_type": "LABEL",
  "generic_name": "DEXTROAMPHETAMINE SACCHARATE, AMPHETAMINE ASPARTATE, DEXTROAMPHETAMINE SULFATE, AND AMPHETAMINE SULFATE",
  "brand_names": ["ADDERALL XR", "ADDERALL"],
  "manufacturer": "Takeda Pharmaceuticals America, Inc.",
  "shortage_status": null,
  "therapeutic_category": ["Central Nervous System Stimulant [EPC]"],
  "dosage_form": "ORAL",
  "boxed_warning": "WARNING: ABUSE, MISUSE, AND ADDICTION ADDERALL XR has a high potential for abuse and misuse...",
  "indications_and_usage": "1 INDICATIONS AND USAGE ADDERALL XR, a central nervous system stimulant, is indicated for...",
  "warnings": "5 WARNINGS AND PRECAUTIONS Risks to Patients with Serious Cardiac Disease...",
  "summary": "[BOXED WARNING] WARNING: ABUSE, MISUSE, AND ADDICTION... | Indications: 1 INDICATIONS AND USAGE...",
  "updated_date": "2026-09-15",
  "relevance_score": 100.0,
  "source_url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=11111111-2222-3333-4444-555555555555",
  "raw_metadata": {
    "set_id": "11111111-2222-3333-4444-555555555555",
    "spl_id": "spl-adderall-001",
    "application_number": ["NDA021303"],
    "product_type": ["HUMAN PRESCRIPTION DRUG"],
    "route": ["ORAL"],
    "has_boxed_warning": true
  }
}
```

### Structured Run Diagnostics (`OUTPUT` Key-Value Store Record)

Alongside dataset records, each run writes a compact `RunSummary` JSON object to the default Key-Value Store under key `OUTPUT` so MCP clients immediately see per-endpoint latency, record counts, billing totals, and warnings:

```json
{
  "drug_query": "amoxicillin",
  "mode": "both",
  "shortage_status": "all",
  "total_candidates": 20,
  "records_returned": 10,
  "records_charged": 10,
  "charge_limit_reached": false,
  "total_latency_ms": 612.4,
  "warnings": [],
  "diagnostics": [
    {
      "source": "FDA_SHORTAGES",
      "status": "empty",
      "latency_ms": 218.5,
      "records_fetched": 0,
      "error_detail": null
    },
    {
      "source": "FDA_LABELS",
      "status": "ok",
      "latency_ms": 598.1,
      "records_fetched": 20,
      "error_detail": null
    }
  ]
}
```

---

## Pay-Per-Event (PPE) Pricing (`drug-record`)

`fda-drug-shortage-and-label-lookup` uses Apify **Pay-Per-Event** monetization with a single transparent billing unit:

- **Event name:** `drug-record`
- **When charged:** Exactly once per verified, deduplicated `DrugIntelligenceRecord` pushed to the default dataset via `Actor.push_data(record.model_dump(), charged_event_name="drug-record")`.
- **Zero charge on bad input or zero matches:** Pydantic v2 `ActorInput` validation runs **before** any API calls or charges; HTTP 404 zero-match responses incur zero charges.
- **Hard budget cap enforcement:** On every push, the Actor inspects `ChargeResult.event_charge_limit_reached` (enforced by `ACTOR_MAX_TOTAL_CHARGE_USD`) and `ACTOR_MAX_PAID_DATASET_ITEMS`, halting immediately and recording `charge_limit_reached: true` in `OUTPUT`.

---

## Apify MCP Server Integration

`fda-drug-shortage-and-label-lookup` is engineered for discovery and sub-4s execution via the **Apify Model Context Protocol (MCP)** server:

- **Limited Permissions:** Configured with `ACTOR_PERMISSION_LEVEL=LIMITED_PERMISSIONS` in `.actor/actor.json` for safe sandboxed tool execution.
- **Sub-4s Latency Budget:** `shortages.json` and `label.json` execute concurrently via `asyncio.gather` with a strict `3.6s` per-source timeout and zero headless browsers, proxies, or external LLM API keys.
- **Context-Window Safe:** Clinical text fields (`boxed_warning`, `indications_and_usage`, `warnings`, `summary`) are cleanly truncated to `<= 600` characters on word boundaries.

### Example MCP Tool Configuration

Add `fda-drug-shortage-and-label-lookup` to your Apify MCP Server Actor allowlist (`--actors your-username/fda-drug-shortage-and-label-lookup`):

```json
{
  "mcpServers": {
    "apify": {
      "command": "npx",
      "args": [
        "-y",
        "@apify/actors-mcp-server",
        "--actors",
        "your-username/fda-drug-shortage-and-label-lookup"
      ],
      "env": {
        "APIFY_TOKEN": "YOUR_APIFY_TOKEN"
      }
    }
  }
}
```

---

## Local Development & Verification

```bash
# Install dependencies
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt

# Run 100% offline unit + Pay-Per-Event subprocess test suite with coverage (>85% enforced)
pytest -v --cov=src

# Run isolated live openFDA integration tests (< 4.0s latency verification)
pytest -v -m live --no-cov
```
