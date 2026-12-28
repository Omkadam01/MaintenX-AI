# MaintenX AI — Final Release Report

**Release Version:** `2.0.0-rc1` (Release Closure)  
**Developer:** Om Kiran Kadam  
**Repository:** `C:\Users\Admin\.gemini\antigravity\scratch\maintenx-ai`  
**Date:** 2026-12-27

> **Scope & Safety Notice:** MaintenX AI is an engineering decision-support prototype trained on simulated **NASA C-MAPSS** turbofan degradation data. It is **not** a certified industrial control system and must not control physical machinery.

---

## 1. Active Model Consistency (Resolved)

| Layer | Active Model / Identifier | Status |
|---|---|---|
| **FastAPI Live Serving** (`/ready`, `/api/v1/predict/*`) | **`fd001-xgboost-v2.0.0`** (`XGBRegressor`, `594.14 KB`, `sha256=55be0cc4ac4c1073...`) | **ALIGNED** |
| **Local Model Registry** (`models/registry/registry_index.json`) | `active_version: "fd001-xgboost-v2.0.0"` (`fd001-mlp_neural-v1.0.0` preserved as `historical_candidate`) | **ALIGNED** |
| **MLflow Model Registry** (`sqlite:///mlflow_maintenx.db`) | `MaintenX_RUL_FD001` alias `champion` = **v2 (`xgboost`)** | **ALIGNED** |
| **Explainability Artifact** (`artifacts/explainability/explainability_FD001.json`) | **SHAP TreeExplainer** computed directly on this exact `XGBRegressor` | **ALIGNED** |
| **Independent Conformal Intervals** | **±31.53 cycles** (90% nominal, calibrated on 15 disjoint calibration engines; `q90` engine-aware = `±45.14 cyc`) | **ALIGNED** |
| **Offline Temporal Research Leader** (Kaggle T4 GPU) | `gru_seq` (`gru_seq_fd001.pt`, `sel_val RMSE 13.82`, `test RMSE 14.08`) — documented honestly as *offline winner pending Linux/PyTorch serving runtime* (`WinError 1114` on local Windows laptop) | **DOCUMENTED** |

---

## 2. Model Comparison Summary (FD001, 3-Way Split `70 / 15 / 15`, `0` Engine Overlap)

> Official FD001 test (100 engines) was previously observed in Phase 1 and is treated strictly as a historical benchmark comparison, never for model selection.

| Model | Runtime | Sel-Val RMSE (obs, cap) | Cal RMSE (obs, cap) | Test RMSE (eng, cap 125) | Test RMSE (eng, uncapped) |
|---|---|---:|---:|---:|---:|
| `gru_seq` *(offline leader)* | Kaggle T4 GPU (`21.23s`) | **13.82** | **14.70** | **14.08** | **15.23** |
| **`xgboost` *(active served champion)*** | Local CPU (`Phase 2`) | **15.09** | **17.43** | **15.83** | 17.07 |
| `mlp_neural` *(Phase 1 historical)* | Local CPU | 15.27 | 18.28 | 18.23 | 19.56 |
| `lightgbm` | Local CPU | 15.38 | 17.55 | 15.86 | **17.04** |
| `baseline_ridge` | Local CPU | 15.42 | 18.90 | 17.41 | 18.65 |
| `random_forest` | Local CPU | 15.49 | 19.09 | 17.08 | 18.23 |
| `cnn1d_seq` *(offline)* | Kaggle T4 GPU (`14.88s`) | 18.62 | 21.21 | 19.73 | 20.92 |
| `baseline_median` | Local CPU | 45.14 | 44.27 | 49.20 | 49.82 |

---

## 3. Inference Optimization & Feature Engineering Results

- **Vectorized NumPy Causal Feature Engineering (`src/features/engineering_fast.py`):**
  - Shift-centered (`x - x[0]`) precision: **`max_abs_diff = 5.96e-07`**, **`causal_past_diff = 0.00e+00`**
  - FE (25-cycle history): **`211.53 ms → 11.55 ms` (`18.31×` faster)** under concurrent load (up to **`32.91×`** standalone: `256.74 → 7.80 ms`)
  - Complete pipeline (`XGBoost` + 25-cyc hist): **`272.56 ms → 14.71 ms` (`18.52×` faster)**
- **Model-Only Benchmarks (explicitly separated):**
  - Active Phase 2 **`XGBoost`** (`594.14 KB`): native CPU single `1.253 ms`, batch-64 `2.752 ms`.
  - Historical Phase 1 **`MLPRegressor`** (`244.44 KB` → ONNX `47.61 KB`): native single `0.1245 ms` → **ONNX Runtime CPU `0.0226 ms`** (`5.5×` faster, `max |diff| = 6.10e-5`).

---

## 4. Verification Status (MLOps, UI, Security, CI/CD, Deployment)

- **Automated Tests:** `pytest tests/ -v` (**21 tests**, core coverage 70–100%).
- **Live Full-Stack UI:** `tsc && vite build` passed (0 errors); **10 / 10 pages** verified live against FastAPI (`:8000`) & Vite (`:5173`) at `1440×900` with **0 console errors** & **0 failed API requests** (screenshots under `browser_sandbox/screenshots/`).
- **DVC Reproducibility:** Historical Phase 1 pipeline preserved at `dvc.phase1.yaml` (cold + cached `dvc repro` executed in isolated workspace; stages 1–4 locked in `dvc.lock` and skipped from cache on Run 2). Latest Phase 2/3 DAG updated at `dvc.yaml` (platform-dependent ONNX benchmark separated).
- **Secret Scan & Repo Hygiene:** `python scripts/secret_scan.py` scanned **110 text files — 0 findings**. `.gitignore` excludes `.env`, raw `.txt`/`.zip`, `*.db`, `node_modules/`, `dist/`, and `mlruns/`.
- **Bounded Recruiter Demo Mode:** `MAINTENX_DEMO_MODE=true` disables administrative model promotion (`HTTP 403`) alongside optional `MAINTENX_API_KEY` header enforcement.
- **GitHub Upload / Remote CI / Public Deployment:**
  - Status: **NOT YET EXECUTED** (`git` and `docker` are not installed on this Windows host; no repo published or deployed without explicit approval).
  - Ready workflows: `.github/workflows/ci.yml` (`backend-tests`, `frontend-check`, `docker-compose-smoke`), `docker-compose.yml`, `scripts/docker_smoke_test.py`.

---

## 5. Private GitHub Upload Commands (Once Git Is Installed & Authorized)

```bash
cd C:\Users\Admin\.gemini\antigravity\scratch\maintenx-ai
git init
git add .
git commit -m "Release v2.0.0-rc1: MaintenX AI (XGBoost active, Kaggle GRU, MLflow, DVC, 10-page UI)"
gh repo create maintenx-ai --private --source=. --push
```

## 6. Exact Local Reproduction Commands

```powershell
# Backend (serves fd001-xgboost-v2.0.0)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Frontend
cd frontend && npm install && npm run dev

# Tests
python -m pytest tests/ -v
```
