# Phase 4 Test Report — MaintenX AI

**Command:** `python -m pytest tests/ -v`  
**Result:** **28 passed, 5 warnings, 0 failed in 9.73s**  
**Python:** 3.13.0 · **Active Model:** `fd001-xgboost-v2.0.0`

## Test Breakdown
- **Unit & Leakage Tests (`tests/unit/test_data_and_leakage.py`):** 9 / 9 PASSED (engine-grouped split, RUL cap, causal future-mutation invariance, constant dropping, sequence boundaries, NASA PHM asymmetry, conformal coverage, drift detector, real FD001 schema).
- **Core API Integration (`tests/integration/test_api.py`):** 5 / 5 PASSED (`/health`, `/ready`, `/metrics`, `/api/v1/models/active`, valid/invalid `/predict/rul`, batch + maintenance, assets/replay/monitoring).
- **Phase 2 Lifecycle & Auth (`tests/integration/test_phase2_lifecycle.py`):** 7 / 7 PASSED (API key auth boundary, promotion/rollback audit, alert ack, security headers, missing sensor 422, replay no-RUL leak, 3-way split).
- **Phase 4 Product & Security (`tests/integration/test_phase4_product_and_security.py`):** 7 / 7 PASSED (`system/info` version/model consistency, sample CSV download + compatible inference with `persisted: false`, incompatible arbitrary machinery CSV rejection, duplicate row rejection, `MAINTENX_DEMO_MODE=true` HTTP `403` lockdown across all 3 persistent mutation routes, rate limiter HTTP `429`, CSV/HTML fleet report exports).

## Real Bug Caught & Fixed During Testing
- `test_exportable_fleet_csv_and_html_reports` caught stale Phase 1 `fd001-mlp_neural-v1.0.0` rows persisted inside `data/maintenx.db` after promoting `fd001-xgboost-v2.0.0`. Reseeding the DB fixed consistency immediately across all 100 assets, reports, and UI views.
