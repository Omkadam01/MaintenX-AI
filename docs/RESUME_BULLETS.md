# Resume-Ready Accomplishments — MaintenX AI

> All bullets below cite **only verified, locally executed results** on NASA C-MAPSS FD001 (no fabricated production claims). Project built by Om Kiran Kadam with transparent AI coding-assistant support (see `docs/AI_ASSISTANCE_DISCLOSURE.md`).

## AI / ML Engineer (Primary Target)

- Engineered **MaintenX AI**, an end-to-end predictive maintenance platform on **NASA C-MAPSS FD001** (100 train / 100 test turbofan engines) using **engine-grouped, lifespan-stratified splitting** (0 engine overlap) and **153 strictly causal time-series features** verified leakage-free via automated pytest mutation tests.
- Benchmarked 6 RUL models (`Median`, `Ridge`, `Random Forest`, `XGBoost`, `LightGBM`, `MLPRegressor`) under a strict validation-only selection protocol: validation-selected `mlp_neural` achieved **15.85 Val RMSE** (**16.27 ± 0.41** multi-seed), **15.85 Test RMSE**, and **5.23 MAE** in the critical `0–30` cycle zone; `xgboost` achieved **15.07 Test RMSE** and **397.4 NASA PHM score**.
- Built a separate `XGBClassifier` early-warning risk model (`≤30` cyc horizon, val-selected threshold `0.92`, **0.990 Test ROC-AUC**, **0.818 Test F1**) and **split-conformal intervals** (±27.53 cycles, **90.0%** val / **92.0%** test coverage).

## Applied AI Engineer

- Designed a full-stack industrial reliability platform pairing a **FastAPI + SQLAlchemy** inference backend (SQLite dev / PostgreSQL Docker) with a **10-page React + TypeScript + Tailwind CSS** dashboard featuring historical sensor replay (zero future RUL exposure), alert acknowledgment, maintenance work orders, and explainability views.
- Implemented **KS-test + PSI input drift detection** verified against an intentionally shifted (+2.5σ) test scenario, clearly distinguishing input distribution shift from ground-truth-confirmed performance degradation.

## Associate Forward Deployed Engineer

- Delivered a reproducible, approval-gated **MLOps lifecycle** with SHA-256 dataset/artifact provenance, `dvc.yaml` pipeline DAG, MLflow logging hooks, `docker-compose.yml` (PostgreSQL + FastAPI + Nginx), GitHub Actions CI, and **14/14 passing pytest unit and integration tests**.
- Hardened serving endpoints with Pydantic v2 finite-number validation, request-size caps, restricted CORS, optional `X-API-Key` auth boundaries, security headers, and Prometheus `/metrics` telemetry.

## AI Systems & Inference Engineer

- Built a reproducible CPU inference benchmark (`benchmarks/benchmark_inference.py`, warm-up + P95 tracking) measuring **`fd001-mlp_neural-v1.0.0`** (244 KB) at **0.124 ms single-record median latency** (P95 **0.222 ms**), **233,662 rec/s** at batch 64, and **354,227 rec/s** at batch 256 on an Intel i5-8350U CPU, with automated ONNX Runtime export/equivalence hooks.
