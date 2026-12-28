# Changelog

## [2.1.0-rc1] — 2026-12-28 (Phase 4)
### Added
- Compatible CSV sensor data ingestion & validation (`GET /api/v1/ingest/sample-csv`, `POST /api/v1/ingest/validate`) with strict C-MAPSS schema enforcement and zero persistence.
- Exportable fleet reports (`GET /api/v1/reports/fleet.csv`, `GET /api/v1/reports/fleet.html` printable HTML/PDF).
- Hypothetical What-If policy & downtime-cost explorer (`WhatIfPlanner.tsx`) with explicit illustrative disclaimers.
- Single-service same-origin SPA serving inside FastAPI (`frontend/dist`), lean `requirements-prod.txt`, multi-stage `Dockerfile`, and `render.yaml` free-tier blueprint.
- System info endpoint (`GET /api/v1/system/info`) and persistent theme preference (`localStorage`).
- In-memory sliding-window rate limiter (`RATE_LIMIT_RPM`) and complete `MAINTENX_DEMO_MODE=true` lockdown across all persistent mutation routes.
- 7 new Phase 4 integration tests covering CSV rejection, demo lockdown, rate limiting, and report exports.

### Changed
- Switched live `MaintenXPredictor.predict_records` from pandas `transform_dataframe` to shift-centered vectorized NumPy `transform_dataframe_fast` (`max_abs_diff = 5.96e-07`, `causal_past_diff = 0.00e+00`).
- Bumped API version from `1.0.0` to `2.1.0-rc1`.

## [2.0.0-rc1] — 2026-12-27 (Phases 1–3)
- NASA C-MAPSS FD001–FD004 acquisition with SHA-256 provenance, 3-way engine-grouped split (`70/15/15`), 8 regression models including Kaggle T4 GPU GRU (`14.08` capped test RMSE), MLflow 3.19 lifecycle, local DVC pipeline, calibrated KS/PSI drift monitoring, SHAP explainability, split-conformal intervals, and 10-page React/FastAPI platform.
