# Changelog

## [2.1.0] — 2026-12-29 (Official Public Release)
### Added
- Published approved cinematic product demonstration video (`docs/demo/MaintenX-AI-Cinematic-Demo.mp4`, `21.57 MB`, `1920×1080`, `30 FPS`, `00:04:04.11`), thumbnail (`MaintenX-AI-Thumbnail.png`), English subtitles (`MaintenX-AI-Subtitles.srt`), and attribution notice (`ATTRIBUTION.md`).
- Embedded clickable demo video thumbnail in `README.md` linking to Google Drive stream and GitHub MP4 download.

### Changed
- Simplified and reorganized the repository tree: consolidated 13 supporting docs/evidence files into `docs/supporting-evidence/` and removed 25 redundant/superseded phase reports, duplicate JSON snapshots, and one-off helper scripts (archived locally outside the repo).
- Finalized release version strings to `2.1.0`.

## [2.1.0-rc1] — 2026-12-28 (Phase 4–5)
### Added
- Compatible CSV sensor data ingestion & validation (`GET /api/v1/ingest/sample-csv`, `POST /api/v1/ingest/validate`) with strict C-MAPSS schema enforcement and zero persistence.
- Exportable fleet reports (`GET /api/v1/reports/fleet.csv`, `GET /api/v1/reports/fleet.html`).
- Hypothetical What-If policy & downtime-cost explorer (`WhatIfPlanner.tsx`) with explicit illustrative disclaimers.
- Single-service same-origin SPA serving inside FastAPI (`frontend/dist`), multi-stage `Dockerfile`, and `render.yaml` free-tier blueprint.
- Rate limiter (`RATE_LIMIT_RPM`) and `MAINTENX_DEMO_MODE=true` lockdown across all persistent mutation routes.
- Brand visual identity (`maintenx-icon.svg`, `maintenx-logo-dark.svg`, `maintenx-logo-light.svg`, `social-preview.png`).
- Comprehensive technical report (`docs/MaintenX-AI-Technical-Report.pdf` + `.md`) and 14-slide presentation (`docs/MaintenX-AI-Presentation.pptx` + `.pdf`).

### Changed
- Switched live `MaintenXPredictor.predict_records` to shift-centered vectorized NumPy `transform_dataframe_fast` (`max_abs_diff = 5.96e-07`, `causal_past_diff = 0.00e+00`).

## [2.0.0-rc1] — 2026-12-27 (Phases 1–3)
- NASA C-MAPSS FD001–FD004 acquisition with SHA-256 provenance, 3-way engine-grouped split (`70/15/15`), 8 regression models including Kaggle T4 GPU GRU (`14.08` capped test RMSE), MLflow 3.19 lifecycle, local DVC pipeline, calibrated KS/PSI drift monitoring, SHAP explainability, split-conformal intervals, and 12-route React/FastAPI platform.
