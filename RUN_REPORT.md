# `fda-drug-shortage-and-label-lookup` — Build & Verification Report

- **Branch:** `auto/overnight-build` (all 4 roadmap tasks completed and checked off in `TASKS.md`)
- **Architecture Parity:** Mirrors `us-recall-shield` (`../fda-recall-actor`) — Pydantic v2 strict validation, async `httpx` retry with exponential backoff, `ChargeResult.event_charge_limit_reached` PPE enforcement (`drug-record`), `"OUTPUT"` Key-Value Store diagnostics, and `>85%` offline `pytest` coverage gate.
- **Runtime:** Python 3.14.7, `apify 3.4.1`, `httpx 0.29.0`, `pydantic 2.14.4`, `rapidfuzz 3.14.6`
- **External Paid APIs / Headless Browsers:** None (100% pure async Python against official public openFDA endpoints)

---

## 1. Test Suite & Coverage Summary

### Offline Suite (`pytest -v --cov=src`)
- **Result:** `42 passed, 2 deselected (@pytest.mark.live), 0 failed` (exit code `0`)
- **Total Coverage on `src/`:** **90.65%** (exceeds `85.0%` target)

| Module | Statements | Missed | Coverage |
| :--- | ---: | ---: | ---: |
| `src/__init__.py` | 1 | 0 | 100% |
| `src/sources/__init__.py` | 0 | 0 | 100% |
| `src/sources/base.py` | 9 | 0 | 100% |
| `src/models.py` | 93 | 1 | 99% |
| `src/scoring.py` | 95 | 3 | 97% |
| `src/utils.py` | 118 | 6 | 95% |
| `src/sources/labels.py` | 92 | 7 | 92% |
| `src/sources/shortages.py` | 125 | 14 | 89% |
| `src/main.py` | 109 | 29 | 73% *(additional subprocess PPE paths verified via `test_actor_ppe.py`)* |
| **TOTAL** | **642** | **60** | **90.65%** |

### Pay-Per-Event (PPE) Subprocess Verification (`tests/test_actor_ppe.py`)
- Executed `src/main.py` in isolated subprocesses with `ACTOR_TEST_PAY_PER_EVENT=true` against an offline localhost fixture HTTP server:
  - Verified `storage/datasets/default/` contains schema-valid `DrugIntelligenceRecord` items ranked with `"Current"` shortages and boxed-warning labels first.
  - Verified `storage/datasets/charging-log/` logs exact `drug-record` events matching the pushed dataset count.
  - Verified `ACTOR_MAX_TOTAL_CHARGE_USD` (triggering `ChargeResult.event_charge_limit_reached`) and `ACTOR_MAX_PAID_DATASET_ITEMS` halt pushing immediately when caps are reached and write `charge_limit_reached: true` to `OUTPUT`.
  - Verified invalid input fails with a non-zero exit code and **0 charged events**.

---

## 2. Live Integration & Measured Latency (`pytest -v -m live --no-cov`)

- **Result:** `2 passed, 0 failed` in **1.94s combined** (all queries well below the `4.0s` MCP latency budget).

| Drug Query (`mode="both"`) | Total Latency | `FDA_SHORTAGES` | `FDA_LABELS` | Returned (Shortages / Labels / Boxed Warnings) |
| :--- | ---: | :--- | :--- | :--- |
| **`amoxicillin`** | `823.15 ms` | `empty` (`0` in `386.58 ms`, graceful HTTP 404) | `ok` (`20` in `737.26 ms`) | `10` (`0` / `10` / `0`) |
| **`Adderall`** | `433.84 ms` | `ok` (`7` in `333.26 ms`) | `ok` (`2` in `422.19 ms`) | `9` (`7` / `2` / `2`) |
| **`albuterol`** | `652.41 ms` | `ok` (`3` in `350.44 ms`) | `ok` (`20` in `641.27 ms`) | `10` (`3` / `7` / `0`) |
| **`semaglutide`** | `588.59 ms` | `ok` (`3` in `345.47 ms`) | `ok` (`5` in `576.52 ms`) | `8` (`3` / `5` / `5`) |

---

## 3. Guardrails & CI Readiness

- **Git Discipline:** All tasks implemented on `auto/overnight-build` with separate atomic conventional commits (`feat:`, `test:`, `docs:`).
- **Apify MCP & CI/CD:** `.actor/actor.json` enforces `LIMITED_PERMISSIONS`; `.github/workflows/deploy.yml` runs `pytest -v --cov=src` before `apify/push-actor-action@v1`.
- **Blocked Items:** `0` blocked tasks.
