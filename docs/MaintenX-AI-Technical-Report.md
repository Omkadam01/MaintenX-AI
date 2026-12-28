# MaintenX AI — Comprehensive Technical Report (Editable Source)

**Version:** `v2.1.0-rc1`  
**Author:** Om Kiran Kadam  
**Repository:** https://github.com/Omkadam01/MaintenX-AI  
**Live Demo:** https://maintenx-ai.onrender.com/ (Render Free Tier, Read-Only Demo Mode)  
**License:** MIT (original software) · NASA C-MAPSS dataset excluded from Git (`THIRD_PARTY_NOTICES.md`)

> Editable companion source to [`docs/MaintenX-AI-Technical-Report.pdf`](MaintenX-AI-Technical-Report.pdf).

## 1. Executive Summary
MaintenX AI is an open-source, zero-budget industrial predictive maintenance and asset intelligence platform built on the NASA C-MAPSS FD001 turbofan run-to-failure benchmark. It pairs leakage-safe engine-grouped modeling with shift-centered vectorized NumPy feature engineering, independent split-conformal prediction intervals, failure-risk classification, SHAP explainability, calibrated KS/PSI drift monitoring, MLflow lifecycle tracking, DVC reproducibility, and a 12-workflow React/TypeScript operations dashboard served by FastAPI.

## 2. Scientific Protocol & Leakage Prevention
- **3-way engine-grouped split (`70 / 15 / 15`, `seed=42`, `0` overlap):** `data/manifests/split_3way_FD001.json` separates dev-train (70 engines), model-selection validation (15 engines), and independent conformal/threshold calibration (15 engines).
- **Historical test reuse disclosure:** The official FD001 test partition (100 engines) was previously observed in Phase 1; Phase 2/3 test metrics represent historical benchmark comparisons, not a newly unseen blind test.
- **Causal features:** `src/features/engineering_fast.py` computes rolling means/stds (`[5, 10, 20]`), lag deltas, and EWM strictly backward per `unit_nr` (`causal_past_diff = 0.00e+00`, `max_abs_diff = 5.96e-07` vs. pandas).

## 3. Model Results (`70/15/15` Split, FD001)
- **Active Served Champion:** `fd001-xgboost-v2.0.0` (`XGBRegressor`, `594.14 KB`) — Sel-Val RMSE `15.09`, Cal RMSE `17.43`, Test RMSE `15.83` (cap 125) / `17.07` (uncap), independent 90% conformal `±31.53` cycles (`92%` test cov).
- **Offline Temporal Leader:** `gru_seq` (Kaggle T4 GPU, `21.23s`) — Sel-Val RMSE `13.82`, Cal RMSE `14.70`, Test RMSE `14.08` (cap) / `15.23` (uncap), NASA PHM score `409.5`, independent conformal `±25.06` cycles (`92%` test cov).
- **Companion Baselines & Models:** `lightgbm` (`15.38` val / `15.86` test cap), `mlp_neural` (`15.27` val / `18.23` test cap), `baseline_ridge` (`15.42` val / `17.41` test cap), `random_forest` (`15.49` val / `17.08` test cap), `cnn1d_seq` (`18.62` val / `19.73` test cap), `baseline_median` (`45.14` val / `49.20` test cap).
- **Failure-Risk Classifier (`XGBClassifier`, ≤30 cyc horizon, cal threshold `0.77`):** Test Precision `0.952`, Recall `0.800`, F1 `0.870`, PR-AUC `0.964`, ROC-AUC `0.988`, False-Alert Rate `0.013`.

## 4. Performance, Security, CI/CD & Deployment
- **End-to-end HTTP `POST /api/v1/predict/rul` (25-cyc hist + SQLite):** `~190–300 ms` → **`31.70 ms` median / `44.55 ms` P95** (`cold_start: 57.11 ms`, RSS `192.33 → 204.18 MB`).
- **Historical Phase 1 MLP ONNX benchmark (separate from XGBoost):** `244.44 KB → 47.61 KB` (`0.1245 ms → 0.0226 ms`, `max |diff| = 6.10e-5`).
- **Security:** `MAINTENX_DEMO_MODE=true` blocks all persistent mutations (`HTTP 403`), rate limiter (`90 RPM` on Render), `2 MB` cap, HTML escaping, zero arbitrary model uploads, `0` secrets across 129 files.
- **Verification:** `28/28` local `pytest` passed; GitHub Actions (`frontend-check`, `backend-tests`, `docker-compose-smoke`) passing on `ubuntu-latest`; deployed on Render Free Tier with build-time NASA C-MAPSS FD001 fetch.

## 5. References
1. Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). *Damage propagation modeling for aircraft engine run-to-failure simulation.* IEEE PHM 2008.
2. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* ACM SIGKDD 2016.
3. Lundberg, S., & Lee, S. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS 2017.
