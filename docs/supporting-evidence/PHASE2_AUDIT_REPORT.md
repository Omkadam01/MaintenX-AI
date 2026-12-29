# MaintenX AI — Phase 2 Independent Technical Audit Report

**Date:** 2026-12-27  
**Auditor Role:** Independent Verification & MLOps Readiness Pass  
**Historical Snapshot:** Phase 1 artifacts preserved unmodified in `artifacts/historical_phase1/`.

---

## 1. Independent Audit Findings & Fixes

| # | Area | Finding | Resolution |
|---|---|---|---|
| 1 | **Dataset Integrity** | Verified all 12 raw NASA C-MAPSS files (FD001–FD004) | **PASS** — every SHA-256 matches `data/manifests/dataset_provenance.json` verbatim. |
| 2 | **Conformal Calibration Independence** | Phase 1 calibrated split-conformal intervals (`±27.53` cyc) on the **same 20 validation engines** used for model selection. | **FIXED in Phase 2** — `src/models/train_phase2.py` introduces a **3-way engine-grouped split (`70 / 15 / 15`)** with zero pairwise overlap (`split_3way_FD001.json`). Conformal residuals and risk threshold are calibrated on **15 independent calibration engines**. |
| 3 | **Capped vs Uncapped & Per-Obs vs Per-Engine Clarity** | Phase 1 primary leaderboard showed per-observation val vs per-engine test side-by-side without explicit uncapped val metrics. | **FIXED in Phase 2** — `phase2_results_FD001.json` explicitly reports `sel_val_per_obs_capped`, `sel_val_per_obs_uncapped`, `sel_val_last_cycle_capped`, `cal_per_obs_capped`, `test_last_cycle_capped`, and `test_last_cycle_uncapped`. |
| 4 | **MLflow Lifecycle** | Phase 1 had graceful hooks only (`mlflow` was not installed). | **VERIFIED in Phase 2** — installed `mlflow 3.19.0`, fixed `skops_trusted_types` for `XGBRegressor` / `LGBMRegressor` / `MLPRegressor`, logged all 6 runs, registered `MaintenX_RUL_FD001` versions `1–3`, and executed full `champion` promotion → `challenger` → rollback lifecycle. |
| 5 | **DVC Pipeline** | `dvc.yaml` was not initialized locally. | **VERIFIED in Phase 2** — installed `dvc 3.68.0`, ran `dvc init --no-scm`, verified all 5 pipeline stages parse cleanly via `dvc status`. |
| 6 | **Drift Detector False Warnings** | Phase 1 unshifted cross-engine sample triggered `warning_drift (crit=0, warn=4)` due to `ks_alpha=0.01` across 17 correlated sensors. | **CALIBRATED in Phase 2** — `ks_alpha=0.001, psi_warning=0.15, psi_critical=0.30` yields **0 / 5 natural critical false alerts** while detecting **100%** of `+0.5σ`, `+1.0σ`, `+2.5σ`, and `sensor_4` variance-inflation shifts. |
| 7 | **PyTorch `WinError 1114`** | VC++ runtime DLLs (`14.44.35211.0`) are present; `torch_cpu.dll` is **307.78 MB** while free physical RAM on host is **0.37 GB (370 MB)**. | **MITIGATED** — no system-wide Windows changes made. Created self-contained Kaggle/Colab notebook `notebooks/maintenx_kaggle_temporal_models.ipynb` (GRU + Temporal 1D-CNN using the exact 3-way split protocol). |

---

## 2. Phase 2 Reproduced Results (3-Way Split `70 / 15 / 15`, FD001)

| Model | Sel-Val RMSE (obs, cap) | Cal RMSE (obs, cap) | Test RMSE (eng, cap 125) | Test RMSE (eng, uncapped) |
|---|---:|---:|---:|---:|
| **`gru_seq` (Kaggle T4 GPU)** | **13.82** | **14.70** | **14.08** | **15.23** |
| `xgboost` (CPU Champion) | 15.09 | 17.43 | 15.83 | 17.07 |
| `mlp_neural` | 15.27 | 18.28 | 18.23 | 19.56 |
| `lightgbm` | 15.38 | 17.55 | 15.86 | 17.04 |
| `baseline_ridge` | 15.42 | 18.90 | 17.41 | 18.65 |
| `random_forest` | 15.49 | 19.09 | 17.08 | 18.23 |
| `cnn1d_seq` (Kaggle T4 GPU) | 18.62 | 21.21 | 19.73 | 20.92 |
| `baseline_median` | 45.14 | 44.27 | 49.20 | 49.82 |

### Independent Conformal & Failure-Risk Calibration (`15` disjoint cal engines)
- **Split-Conformal (90% nominal):** half-width **±31.53 cycles** (honestly wider than Phase 1's coupled ±27.53 cycles); empirical coverage: **90.05%** (cal, n=3,175), **92.0%** (official test capped, n=100), **90.0%** (official test uncapped, n=100).
- **Failure-Risk Classifier (`XGBClassifier`, ≤30 cyc horizon, cal threshold `0.77`):** Official Test **Precision 0.952**, **Recall 0.800**, **F1 0.870**, **PR-AUC 0.964**, **ROC-AUC 0.988**, **False-Alert Rate 0.013**, **Missed-Alert Rate 0.200**.

---

## 3. MLflow Lifecycle Evidence (`sqlite:///mlflow_maintenx.db`)

- **Experiment:** `MaintenX-Phase2-FD001` (**6 runs logged**)
- **Registered Model:** `MaintenX_RUL_FD001`
  - Version `2`: `xgboost` (`sel_val_rmse = 15.086`)
  - Version `3`: `mlp_neural` (`sel_val_rmse = 15.265`)
- **Executed Alias Transitions:**
  1. `promote_initial_champion` → `champion` = v2 (`xgboost`)
  2. `test_promotion_to_challenger` → `champion` = v3 (`mlp_neural`)
  3. `rollback_to_validated_champion` → `champion` = v2 (`xgboost`)

---

## 4. Split-Stage Inference, Memory & ONNX Equivalence Benchmark

Source: `benchmarks/inference_benchmark_phase2_FD001.json` (Intel i5-8350U, CPU-only, RSS `203.42 → 241.42 MB`, delta `+38.0 MB`):

| Stage | Native `joblib` CPU | ONNX Runtime CPU | Speedup / Notes |
|---|---:|---:|---|
| Model size | `244.44 KB` | **`47.61 KB`** | **5.1× smaller** |
| Feature engineering (single, 25-cyc hist) | `64.73 ms` median (`P95 123.76 ms`) | — | Dominant bottleneck! |
| Feature engineering (`batch=64`) | `124.66 ms` median (`P95 167.66 ms`) | — | Pandas groupby/rolling |
| Model-only (`batch=1`) | `0.1245 ms` (`P95 0.4077 ms`) | **`0.0226 ms` (`P95 0.0236 ms`)** | **5.5× faster** |
| Model-only (`batch=64`) | `0.2654 ms` (`241,145 rec/s`) | **`0.0664 ms` (`963,855 rec/s`)** | **4.0× faster** |
| Model-only (`batch=256`) | `0.5747 ms` (`445,450 rec/s`) | **`0.1487 ms` (`1,721,587 rec/s`)** | **3.9× faster** |
| Numerical equivalence (`batch=256`) | reference | **`max |diff| = 6.10e-5`** | PASS (`<= 1e-4`) |
| Complete pipeline (single, 25-cyc hist) | `68.79 ms` median | — | FE accounts for ~94% |
| End-to-end HTTP `POST /api/v1/predict/rul` | ~`190–300 ms` | — | Includes validation + SQLite commit |

## 5. Test Coverage & Remaining Environment Blockers

- **`python -m pytest tests/ --cov=src --cov=backend --cov-report=term-missing -v`:** **21 passed, 0 failed, 5 warnings in 38.68s**
  - Core module coverage: `config.py` **100%**, `db/models.py` **100%**, `schemas/api.py` **98%**, `db/database.py` **95%**, `features/engineering.py` **92%**, `data/loader.py` **89%**, `monitoring/drift.py` **87%**, `inference/predictor.py` **83%**, `backend/app/main.py` **71%**, `data/split.py` **70%**. (Overall **46%** including CLI-only scripts.)
- **Host Blockers (NOT fabricated as passed):**
  - `node` / `npm` not installed → React frontend `tsc && vite build` and Playwright UI automation require installing Node.js 20+ (e.g., `winget install OpenJS.NodeJS.LTS`).
  - `docker` not installed → Local Docker Compose build/smoke not run; remote `docker-compose-smoke` job added to `.github/workflows/ci.yml` using `scripts/docker_smoke_test.py`.
  - PyTorch GPU/CPU temporal training (`GRU` / `1D-CNN`) blocked locally by 370 MB free RAM → Kaggle-ready notebook provided at `notebooks/maintenx_kaggle_temporal_models.ipynb`.
