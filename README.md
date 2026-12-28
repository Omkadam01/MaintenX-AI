# MaintenX AI — Industrial Asset Intelligence & Predictive Maintenance Platform

[![CI](https://github.com/Omkadam01/MaintenX-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/Omkadam01/MaintenX-AI/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-334155.svg)](requirements-prod.txt)
[![React + TypeScript](https://img.shields.io/badge/Frontend-React%20%2B%20TypeScript-0d9488.svg)](frontend/)

**Developer:** Om Kiran Kadam  
**Repository:** [github.com/Omkadam01/MaintenX-AI](https://github.com/Omkadam01/MaintenX-AI)  
**Dataset:** NASA C-MAPSS Turbofan Engine Degradation Simulation (FD001 primary benchmark; excluded from Git and retrieved reproducibly via `src.data.acquire`)

> **Scope & Safety Notice:** MaintenX AI is an engineering decision-support prototype trained on simulated **NASA C-MAPSS** turbofan degradation data. It is **not** a certified industrial control system, has not been validated on unrelated machinery, and must not automatically control physical equipment.

---

## Key Verified Results (`v2.1.0-rc1` — NASA C-MAPSS FD001)

- **Active Served Champion (consistent across API, DB, Registry, MLflow & SHAP):** **`fd001-xgboost-v2.0.0`** (`XGBRegressor`, `594.14 KB`, 3-way engine-grouped split `70/15/15`, `0` overlap) — Sel-Val RMSE **15.09**, Cal RMSE **17.43**, historical FD001 Test RMSE **15.83** (cap 125) / **17.07** (uncapped), independent split-conformal **±31.53 cycles**.
- **Offline Temporal Research Leader (Kaggle T4 GPU):** **`gru_seq`** (`gru_seq_fd001.pt`) — Sel-Val RMSE **13.82**, Cal RMSE **14.70**, Test RMSE **14.08** (cap) / **15.23** (uncap), NASA PHM score **409.5**, independent conformal **±25.06 cycles (92.0% test coverage)**.
- **Vectorized NumPy Serving Speedup:** Shift-centered causal rolling features (`src/features/engineering_fast.py`, `max_abs_diff = 5.96e-07`, causal diff `0.00e+00`) cut end-to-end HTTP `POST /api/v1/predict/rul` latency (25-cycle history + Pydantic + SQLite commit) from `~190–300 ms` down to **`31.70 ms` median / `44.55 ms` P95** (`cold_start: 57.11 ms`, RSS `192 → 204 MB`).
- **Practical Workflows:** Compatible CSV ingestion (strict 26-column schema check, safely rejects unrelated machinery CSVs, `persisted: false`), historical sensor replay (zero future RUL exposure), hypothetical What-If policy explorer, exportable CSV / Printable HTML-PDF / JSON reports, KS/PSI drift monitoring, and bounded public demo mode (`MAINTENX_DEMO_MODE=true`).
- **Verified Quality & CI:** **28 / 28** local `pytest` tests passed; GitHub Actions (`frontend-check`, `backend-tests`, `docker-compose-smoke`) **3 / 3 passing** on `ubuntu-latest`.

> **License:** Original MaintenX AI software is licensed under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for NASA C-MAPSS provenance and third-party notices, [SECURITY.md](SECURITY.md) for vulnerability reporting, and [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.

---

## Quickstart (Local Windows / Linux)

```powershell
# 1. Install core Python dependencies
pip install -r requirements.txt

# 2. Acquire & verify NASA C-MAPSS dataset (all 4 subsets)
python -m src.data.acquire --subsets FD001 FD002 FD003 FD004

# 3. Audit dataset & create engine-grouped split manifest
python -m src.data.audit --subsets FD001

# 4. Train, evaluate, register champion, compute conformal intervals & SHAP/importance
python -m src.models.train --subset FD001

# 5. Verify drift detector & run CPU inference benchmark
python -m scripts.run_drift_test
python -m benchmarks.benchmark_inference --subset FD001

# 6. Run automated unit & integration tests
python -m pytest tests/ -v

# 7. Start FastAPI backend (SQLite dev mode, auto-seeds 100 C-MAPSS assets)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# 8. Start React + TypeScript frontend (requires Node.js 20+)
cd frontend
npm install
npm run dev
```

Or run steps 2–6 in one command:
```powershell
./scripts/run_all.ps1
```

### Docker Compose (Backend + Frontend + PostgreSQL)

```bash
cp .env.example .env
docker compose up --build
```
- API & Swagger docs: `http://localhost:8000/docs`
- Prometheus metrics: `http://localhost:8000/metrics`
- Frontend UI: `http://localhost:3000`

---

## Repository Structure

```text
maintenx-ai/
├── backend/app/          # FastAPI REST API, SQLAlchemy models, Pydantic schemas
├── frontend/src/         # React + TypeScript + Tailwind CSS (10 pages)
├── src/
│   ├── data/             # acquire.py, loader.py, split.py, audit.py
│   ├── features/         # Causal TabularFeaturePipeline & sequence builder
│   ├── models/           # train.py, optional train_torch_seq.py
│   ├── evaluation/       # Regression, classification, NASA PHM score, conformal
│   ├── inference/        # MaintenXPredictor real artifact serving engine
│   └── monitoring/       # KS-test + PSI input drift detection
├── configs/              # Versioned experiment config (default.yaml)
├── data/manifests/       # Dataset SHA-256 provenance & split_FD001.json
├── models/               # Saved artifacts & registry_index.json
├── artifacts/            # EDA, evaluation reports, plots, explainability JSON
├── benchmarks/           # Reproducible CPU inference benchmark
├── scripts/              # run_drift_test.py, run_all.ps1
├── tests/                # Unit (leakage/metrics/drift) & FastAPI integration tests
├── docs/                 # 18 comprehensive technical & interview docs
├── dvc.yaml              # Reproducible DVC-compatible pipeline DAG
├── docker-compose.yml    # PostgreSQL + FastAPI + Nginx React frontend
└── .github/workflows/    # GitHub Actions CI workflow
```

---

## Documentation Index

- [Architecture](docs/ARCHITECTURE.md)
- [Dataset Audit](docs/DATASET_AUDIT.md)
- [Data Licenses & Citations](docs/DATA_LICENSES.md)
- [ML Methodology](docs/ML_METHODOLOGY.md)
- [Experimental Results](docs/EXPERIMENTAL_RESULTS.md)
- [Model Card](docs/MODEL_CARD.md)
- [MLOps Workflow](docs/MLOPS_WORKFLOW.md)
- [API Reference](docs/API_REFERENCE.md)
- [Deployment Guide](docs/DEPLOYMENT.md)
- [Security Controls](docs/SECURITY.md)
- [Test Results](docs/TEST_RESULTS.md)
- [Inference Benchmarks](docs/BENCHMARKS.md)
- [Known Limitations](docs/LIMITATIONS.md)
- [Demo Runbook](docs/DEMO_RUNBOOK.md)
- [Interview Preparation (32 Q&A)](docs/INTERVIEW_PREPARATION.md)
- [Resume Bullets (Role-Specific)](docs/RESUME_BULLETS.md)
- [AI Assistance Disclosure](docs/AI_ASSISTANCE_DISCLOSURE.md)
