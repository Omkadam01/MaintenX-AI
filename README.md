# MaintenX AI — Intelligent Asset Reliability & Predictive Maintenance Platform

**Developer:** Om Kiran Kadam  
**Category:** Industrial AI · Time-Series ML · MLOps · Full-Stack Engineering  
**Dataset:** NASA C-MAPSS Turbofan Engine Degradation Simulation (FD001–FD004 acquired; FD001 primary benchmark)

> **Scope Notice:** MaintenX AI is an engineering decision-support prototype using simulated NASA C-MAPSS data. It is **not** a certified industrial control system and does not automatically control physical machinery.

---

## Key Verified Results (NASA C-MAPSS FD001)

- **Zero-leakage engine-grouped split:** 80 dev-train engines (16,590 rows), 20 validation engines (4,041 rows), 100 official held-out test engines (**0 engine overlap**).
- **153 strictly causal engineered features** (rolling means/stds over `[5, 10, 20]` cycles, lag deltas, EWM, cycle elapsed); 7 constant raw columns dropped using dev-train split only.
- **Validation-selected champion:** `fd001-mlp_neural-v1.0.0` (`MLPRegressor`, 244.4 KB) — Val RMSE **15.85** cycles (MAE **10.83**, R² **0.856**); Official Test RMSE **15.85** (cap 125), MAE **11.47**, R² **0.843**, Critical-zone (`0–30` cyc) MAE **5.23** cycles.
- **Strong gradient-boosted runner-up:** `xgboost` achieved Official Test RMSE **15.07** and NASA PHM asymmetric score **397.4** (vs `mlp_neural` 662.9) — kept as candidate to avoid post-hoc test-set selection.
- **Task B Failure-Risk Classifier (`XGBClassifier`, ≤30 cyc horizon, val-selected threshold `0.92`):** Val F1 **0.868**, Official Test F1 **0.818**, Test ROC-AUC **0.990**.
- **Task C Split-Conformal Intervals (90% nominal):** ±**27.53 cycles** half-width; empirical coverage **90.0%** (val), **92.0%** (official test).
- **CPU Inference Benchmark (Intel i5-8350U, native joblib):** Single-record median **0.124 ms** (P95 **0.222 ms**); Batch-64 **233,662 rec/s**; Batch-256 **354,227 rec/s**.
- **Automated Tests:** **14 / 14 `pytest` tests passed** in 10.34 s.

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
