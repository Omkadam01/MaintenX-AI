# MaintenX AI — Phase 4 Initial Independent Audit

**Date:** 2026-12-28  
**Baseline Version:** `v2.0.0-rc1`  
**Workspace:** `C:\Users\Admin\.gemini\antigravity\scratch\maintenx-ai`

## 1. Environment & Tooling Findings

| Tool / Runtime | Status | Detail |
|---|---|---|
| Python (serving) | Available | `C:\Users\Admin\AppData\Local\Programs\Python\Python313\python.exe` (Python 3.13.0) |
| Default `python` on PATH | Warning | Resolves to `C:\Python315\python.exe` (without project deps — always invoke Python 3.13 explicitly or use venv) |
| Node.js / npm | Available | `v26.15.1` / `11.1.0` |
| Git | **MISSING** | Not installed on host PATH |
| Docker | **MISSING** | Not installed on host PATH |
| GitHub CLI (`gh`) | **BLOCKED (wrong account)** | Authenticated as **`omkadam78`** (secondary). Publishing MUST use primary account **`Omkadam01`** — publishing paused until re-authenticated. |

## 2. Independent Verification of Baseline Claims

| Item | Status | Finding |
|---|---|---|
| Active registry (`models/registry/registry_index.json`) | Verified | `active_version: "fd001-xgboost-v2.0.0"` (`XGBRegressor`, `594.14 KB`, `sel_val RMSE 15.09`, `test RMSE 15.83 cap`). `fd001-mlp_neural-v1.0.0` preserved as `candidate`. |
| Scientific disclosure | Verified | Official FD001 test (100 engines) was previously observed in Phase 1; must be framed as historical benchmark comparison, not a fresh blind test. |
| Serving feature pipeline | **Performance debt** | `src/inference/predictor.py` still calls slow pandas `self.pipeline.transform_dataframe(...)` instead of the verified shift-centered vectorized NumPy `transform_dataframe_fast` (`18.3×–32.9×` faster, `max_abs_diff = 5.96e-07`). |
| API version & demo-mode gaps | **Security debt** | `config.py` still reports `version="1.0.0"`. `MAINTENX_DEMO_MODE=true` only blocked `/api/v1/models/promote`; it did NOT block persistent mutations on `/api/v1/alerts/{id}/acknowledge` or `/api/v1/maintenance`, and had no in-memory rate limiter. |
| Product gaps for Phase 4 | Identified | Missing: compatible CSV upload/validation workflow (`POST /api/v1/ingest/validate` + sample CSV download), exportable CSV/HTML reports, same-origin static frontend serving for single-service Render free-tier deployment, and lean `requirements-prod.txt` excluding training/MLflow/PyTorch/ONNX bloat. |
| Frontend build | Verified | `frontend/dist` requires fresh rebuild after Phase 4 UI/UX upgrades. |
| DVC latest pipeline | Partial | `dvc.yaml` updated to Phase 2/3 DAG; `dvc.phase1.yaml` preserves historical Phase 1 pipeline. |

## 3. Prioritized Phase 4 Action Plan

1. **Serving speedup:** Switch `MaintenXPredictor.predict_records` to `transform_dataframe_fast` with parity verification.
2. **Security hardening:** Enforce `MAINTENX_DEMO_MODE=true` across ALL persistent mutation routes, add bounded in-memory sliding-window rate limiter, upload-size limits, CSV sanitization, and `docs/SECURITY_AND_DEMO_POLICY.md`.
3. **Practical workflows:** Add CSV ingestion/validation + downloadable sample CSV, exportable CSV/printable-HTML reports, and bounded client-side what-if maintenance/threshold/cost explorer.
4. **Lightweight single-service deployment:** Add `requirements-prod.txt`, multi-stage `Dockerfile` (builds React dist + runs lean FastAPI serving SPA on same origin), and `render.yaml`.
5. **UI/UX refinement:** Upgrade visual polish (clean typography, restrained industrial dark/light palette, persistent theme, accessibility, Overview/Data Ingestion/What-If/Reports workflows) and verify across desktop, tablet, and mobile viewports in a real browser.
6. **Tests & benchmarks:** Re-run and expand `pytest`, capture fresh Phase 4 before/after performance measurements (`benchmarks/phase4_performance_report.json`), and write complete Phase 4 docs.
7. **External blockers:** Pause GitHub publishing (`omkadam78` → `Omkadam01` + Git install) and Render deployment until authorized.
