# MaintenX AI — Phase 3 Final Release & Verification Report

**Release Date:** 2026-12-27  
**Repository:** `C:\Users\Admin\.gemini\antigravity\scratch\maintenx-ai`  
**Historical Artifacts Preserved:** `artifacts/historical_phase1/` (unmodified) · `dvc.lock` generated in isolated workspace `maintenx-ai-dvc-repro/`.

---

## 1. Requirement Verification Matrix

| Requirement | Status | Evidence |
|---|---|---|
| Real NASA C-MAPSS acquisition & SHA-256 provenance | **VERIFIED** | All 12 files (FD001–FD004) match `data/manifests/dataset_provenance.json` verbatim. |
| Leakage-safe engine-grouped 3-way split (`70/15/15`) | **VERIFIED** | `data/manifests/split_3way_FD001.json` (0 overlap across train/val/cal). |
| Historical FD001 test reuse disclosure | **VERIFIED** | Documented in `artifacts/evaluation/phase3_conformal_audit.json` & below. |
| Engine-aware conformal calibration audit | **VERIFIED** | 4 protocols compared on 15 disjoint calibration engines (`phase3_conformal_audit.json`). |
| Kaggle temporal DL integration (GRU & 1D-CNN) | **VERIFIED** | Imported safely with SHA-256 manifest (`models/artifacts/FD001/temporal/import_manifest.json`); metrics saved in `artifacts/evaluation/temporal_results_FD001.json`. |
| MLflow 3.19 tracking, registry, alias promotion & rollback | **VERIFIED** | `MaintenX-Phase2-FD001` (6 runs), `MaintenX_RUL_FD001` v1–v3, promotion → challenger → rollback executed. |
| DVC actual `dvc repro` + cache-hit verification | **PARTIAL** | 4/5 stages (`acquire_data`, `audit_and_split`, `train_and_evaluate`, `drift_verification`) executed cold, matched Phase 1 metrics bit-for-bit, locked in `dvc.lock`, and **skipped from cache** on Run 2. Stage 5 (`inference_benchmark`) hit Windows `0xC0000005` (`3221225477`) in the isolated `skl2onnx`+`onnxruntime` subprocess. |
| Separate Phase 2 `XGBoost` vs Phase 1 `MLP` benchmark | **VERIFIED** | Explicitly separated in `benchmarks/inference_benchmark_phase3_FD001.json` (`MLP` ONNX speedup never attributed to `XGBoost`). |
| Vectorized NumPy causal feature engineering | **VERIFIED** | `src/features/engineering_fast.py`: **18.3×–32.9× faster**, `max_abs_diff = 5.96e-07`, `causal_past_diff = 0.00e+00`. |
| Frontend TypeScript + Vite production build | **VERIFIED** | `node v26.15.1` / `npm 11.1.0`: `npm install` (171 pkgs) & `tsc && vite build` passed (0 errors, 19.35s). |
| Live 10-page browser QA & Explainability fix | **VERIFIED** | All **10 / 10 pages** verified live at `1440×900` against real FastAPI backend (`:8000`) with **0 console errors** & **0 failed API requests** after fixing `Explainability` with real SHAP TreeExplainer values. |
| Pytest suite + code coverage | **VERIFIED** | **21 / 21 passed** (`pytest --cov=src --cov=backend`, 38.68s). Core coverage: 70–100% (46% overall incl. CLI scripts). |
| Local Docker / Compose build & smoke | **BLOCKED** | `docker` is not installed on this Windows host. `docker-compose.yml` & `scripts/docker_smoke_test.py` ready. |
| GitHub Actions remote CI execution | **BLOCKED** | `git` not installed / repo not published (requires explicit approval). |
| Public deployment | **NOT IMPLEMENTED** | Requires explicit approval (per project constraints). |

---

## 2. Scientific Evaluation Audit & Full Model Comparison (FD001, 3-Way Split `70 / 15 / 15`)

> **Test-Set Reuse Disclosure:** The official FD001 test partition (100 engines) was previously observed during Phase 1 and Phase 2 reports. Phase 3 metrics on FD001 test must be treated strictly as **historical benchmark comparisons**, not a newly unseen blind test set. Model-selection criteria are frozen to `selection_val` RMSE (never official test metrics).

| Model | Runtime | Sel-Val RMSE (obs, cap) | Cal RMSE (obs, cap) | Test RMSE (eng, cap 125) | Test RMSE (eng, uncapped) | Test NASA Score | Conformal ±cyc (test cov) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`gru_seq`** | Kaggle T4 GPU (21.23s) | **13.82** | **14.70** | **14.08** | **15.23** | **409.5** | **±25.06 (92.0%)** |
| `xgboost` | Local CPU (Phase 2) | 15.09 | 17.43 | 15.83 | 17.07 | — | ±31.53 (92.0%) |
| `mlp_neural` | Local CPU (Phase 2) | 15.27 | 18.28 | 18.23 | 19.56 | — | — |
| `lightgbm` | Local CPU (Phase 2) | 15.38 | 17.55 | 15.86 | 17.04 | — | — |
| `baseline_ridge` | Local CPU (Phase 2) | 15.42 | 18.90 | 17.41 | 18.65 | — | — |
| `random_forest` | Local CPU (Phase 2) | 15.49 | 19.09 | 17.08 | 18.23 | — | — |
| `cnn1d_seq` | Kaggle T4 GPU (14.88s) | 18.62 | 21.21 | 19.73 | 20.92 | 1,226.8 | ±34.11 (92.0%) |
| `baseline_median` | Local CPU (Phase 2) | 45.14 | 44.27 | 49.20 | 49.82 | — | — |

### Imported Kaggle Artifact Checksums (`models/artifacts/FD001/temporal/import_manifest.json`)
- `gru_seq_fd001.pt`: `175,515 bytes` · `sha256=0360e405fc722e62314454ad5c97503780ea70b5a30655d64ad5074f0ff6485c`
- `cnn1d_seq_fd001.pt`: `93,829 bytes` · `sha256=19ff25e0959530e4df9f08fff9d3ed8ffcc6c0ec4eef34685f6c8d4a8461ffa6`
- `temporal_results_FD001.json`: `1,953 bytes` · `sha256=e5240850f598a296f7114a78b78c2adc54e07810693baf372854d9a00bf6daf2`

### Engine-Aware Conformal Calibration Audit (`phase3_conformal_audit.json`, `XGBoost`, 15 cal engines)
| Protocol | `n` | Half-Width | Test Cov (cap) | Test Cov (uncap) | Key Limitation |
|---|---:|---:|---:|---:|---|
| `naive_observation_level` | 3,175 | ±31.53 cyc | 92.0% | 90.0% | Treats autocorrelated cycles as i.i.d. |
| `per_engine_last_cycle` | 15 | ±6.86 cyc | 48.0% | 46.0% | Train endpoints are all near `RUL=0`; under-covers truncated test engines |
| `per_engine_q90_residual` | 15 | ±45.14 cyc | 99.0% | 99.0% | Conservative engine-grouped bound |
| `per_engine_max_residual` | 15 | ±52.94 cyc | 99.0% | 99.0% | Worst-case simultaneous bound (very wide) |

---

## 3. Benchmark Discrepancy Resolution & Feature Engineering Speedup

Source: `benchmarks/inference_benchmark_phase3_FD001.json`

- **Clarification:** The earlier `244.44 KB → 47.61 KB` ONNX benchmark (`0.0226 ms`, 5.5× faster) evaluated **Phase 1 `MLPRegressor`** (`models/artifacts/FD001/mlp_neural.joblib`), **NOT** the Phase 2 `XGBoost` champion.
- **Phase 2 `XGBoost` Champion (measured separately):** `models/artifacts/FD001_phase2/xgboost.joblib` — **`594.14 KB`**, native CPU single **`1.253 ms`**, batch-64 **`2.752 ms`**.
- **Vectorized NumPy Causal Feature Engineering (`src/features/engineering_fast.py`):**
  - Shift-centering (`x - x[0]`) eliminated float32 cancellation on large-offset sensors (`max_abs_diff = 5.96e-07`, `causal_past_diff = 0.00e+00`).
  - Feature engineering (25-cycle history): **`211.53 ms → 11.55 ms` (`18.31×` faster)** under concurrent load (up to **`32.91×` faster**, `256.74 → 7.80 ms`, standalone).
  - Complete pipeline (`XGBoost` + 25-cycle history): **`272.56 ms → 14.71 ms` (`18.52×` faster)** under load (`191.67 → 9.05 ms`, **`21.17×` faster**, standalone).

---

## 4. Live 10-Page Frontend Verification & Screenshots

Verified against live FastAPI (`127.0.0.1:8000`) and Vite (`127.0.0.1:5173`) at `1440×900` — **0 console errors, 0 failed API requests**:
- All 10 pages OK: `Fleet Overview` (`100` assets: 75 healthy, 5 warning, 20 critical), `Asset Explorer`, `Predictive Maintenance` (live prediction `119.9 cyc [92.4, 147.4]`), `Sensor Replay`, `Model Performance`, `MLOps & Registry`, `Monitoring & Drift`, `Alerts & Maintenance`, `Explainability` (fixed with real SHAP TreeExplainer values: top features `cycle_elapsed: 8.106`, `sensor_15_rmean_10: 4.318`, `sensor_4_rmean_10: 3.951`), `Settings & Audit`.
- Captured screenshots:
  - `browser_sandbox/screenshots/step_9_shot_1.png` (Fleet Overview)
  - `browser_sandbox/screenshots/step_9_shot_2.png` (Sensor Replay)
  - `browser_sandbox/screenshots/step_11_shot_1.png` (Model Performance)
  - `browser_sandbox/screenshots/step_24_shot_1.png` (Explainability — fixed SHAP chart)

---

## 5. Remaining Limitations

- Local `docker` & `git` unavailable → Docker Compose & remote GitHub Actions CI are configured (`ci.yml`) but not executed.
- Local PyTorch DLL `WinError 1114` (370 MB free RAM vs 308 MB `torch_cpu.dll`) → temporal DL trained reproducibly on Kaggle T4 GPU and imported safely.
- `dvc repro` stage 5 (`inference_benchmark`) hit Windows `0xC0000005` in the isolated `skl2onnx`+`onnxruntime` subprocess; stages 1–4 locked and cached cleanly.
- Project is strictly an engineering decision-support prototype using simulated NASA C-MAPSS data (not certified for physical machinery control).
