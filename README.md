<p align="center">
  <img src="docs/assets/maintenx-logo-dark.svg" alt="MaintenX AI" width="340" />
</p>

<p align="center">
  <strong>Industrial Asset Intelligence &amp; Predictive Maintenance Platform</strong><br/>
  <a href="https://maintenx-ai.onrender.com/">Live Demo (Render Free Tier)</a> ·
  <a href="docs/MaintenX-AI-Technical-Report.pdf">Technical Report (PDF)</a> ·
  <a href="docs/MaintenX-AI-Presentation.pptx">Presentation (PPTX)</a> ·
  <a href="docs/MaintenX-AI-Presentation.pdf">Slides (PDF)</a>
</p>

<p align="center">
  <a href="https://github.com/Omkadam01/MaintenX-AI/actions/workflows/ci.yml"><img src="https://github.com/Omkadam01/MaintenX-AI/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0f766e.svg" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Python-3.12%2B-334155.svg" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/React%20%2B%20TypeScript-Vite-0d9488.svg" alt="React TypeScript" />
</p>

> **Scope & Safety Notice:** MaintenX AI is an engineering decision-support prototype trained on simulated **NASA C-MAPSS** turbofan degradation data (`FD001`). It is **not** a certified industrial control system, has not been validated on unrelated machinery, and must not automatically control physical equipment.

---

## Key Verified Results (`v2.1.0-rc1` — 3-Way Split `70 / 15 / 15`, `0` Overlap)

| Role | Model | Sel-Val RMSE (obs) | Cal RMSE (obs) | Historical Test RMSE (cap 125) | Historical Test RMSE (uncap) |
|---|---|---:|---:|---:|---:|
| **Active Served Champion** | **`fd001-xgboost-v2.0.0`** | **15.09** | **17.43** | **15.83** | 17.07 |
| **Offline Research Leader** | `gru_seq` *(Kaggle T4 GPU)* | **13.82** | **14.70** | **14.08** | **15.23** |
| Baseline | `baseline_ridge` | 15.42 | 18.90 | 17.41 | 18.65 |
| Baseline | `baseline_median` | 45.14 | 44.27 | 49.20 | 49.82 |

> **Test-Set Reuse Disclosure:** Official `FD001` test (100 engines) was previously observed in Phase 1; Phase 2/3 test metrics are historical benchmark comparisons, not a newly unseen blind test.

- **Inference Speedup:** Shift-centered vectorized NumPy (`src/features/engineering_fast.py`, `max |diff| = 5.96e-07`, causal diff `0.00e+00`) cut end-to-end HTTP `POST /api/v1/predict/rul` latency (25-cyc history + SQLite) from `~190–300 ms` to **`31.70 ms` median / `44.55 ms` P95** (`cold_start: 57.11 ms`, RSS `192 → 204 MB`).
- **Uncertainty & Risk:** Independent 90% split-conformal intervals (`±31.53 cyc` XGBoost, `±25.06 cyc` GRU, `92%` test cov); separate `XGBClassifier` risk model (`≤30 cyc`: Test ROC-AUC **`0.988`**, F1 **`0.870`**).
- **Drift Calibration:** Bonferroni-tightened KS/PSI yields **`0/5` natural critical false alerts** and detects `100%` of `+0.5σ`, `+1.0σ`, `+2.5σ`, and variance-inflation shifts.
- **Public Demo Security:** `MAINTENX_DEMO_MODE=true` blocks all persistent mutations (`HTTP 403`), rate limiter (`90 RPM`), strict CSV compatibility check (`persisted: false`), `0` secrets across 129 files.

---

## Core Capabilities

- **Operations Overview & Asset Explorer:** 100 historical NASA C-MAPSS FD001 trajectories with predicted RUL, uncertainty intervals, and sensor histories.
- **RUL Forecasting & Sensor Replay:** Live XGBoost inference and step-by-step historical replay with zero future RUL exposure.
- **Compatible CSV Ingestion:** Downloadable 30-row sample CSV, strict 26-column schema validation, safe rejection of unrelated machinery data, zero persistence.
- **What-If Planner & Exportable Reports:** Hypothetical policy/cost explorer plus one-click CSV, Printable HTML/PDF, and JSON fleet exports.
- **MLOps, Drift & SHAP Explainability:** Model registry provenance, calibrated drift detection, and SHAP TreeExplainer values computed directly on active `fd001-xgboost-v2.0.0`.

---

## Quickstart

```bash
# Local development (CPU-only)
pip install -r requirements.txt
python -m src.data.acquire --subsets FD001
python -m pytest tests/ -v
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Frontend (separate terminal)
cd frontend && npm install && npm run dev
```

### Single-Service Docker (Same Architecture as Render Free Tier)
```bash
docker build -t maintenx-ai .
docker run -p 8000:8000 maintenx-ai
```

---

## Documentation & Deliverables

- **[Technical Report (PDF)](docs/MaintenX-AI-Technical-Report.pdf)** · [Editable Source (MD)](docs/MaintenX-AI-Technical-Report.md)
- **[Project Presentation (PPTX)](docs/MaintenX-AI-Presentation.pptx)** · [Slides (PDF)](docs/MaintenX-AI-Presentation.pdf)
- **[Demo Video Script & Storyboard](docs/DEMO_VIDEO_SCRIPT.md)**
- **[Architecture](docs/ARCHITECTURE.md)** · **[Product Roadmap](docs/PRODUCT_ROADMAP.md)** · **[Security Policy](SECURITY.md)** · **[Contributing](CONTRIBUTING.md)** · **[Third-Party Notices](THIRD_PARTY_NOTICES.md)**
- **[Dataset Provenance](data/manifests/dataset_provenance.json)** · **[Phase 4 Performance Report](docs/PHASE4_PERFORMANCE_REPORT.md)** · **[Phase 4 Test Report](docs/PHASE4_TEST_REPORT.md)**

## License

Original MaintenX AI software is licensed under the **[MIT License](LICENSE)** (`Copyright (c) 2026 Om Kiran Kadam`).  
NASA C-MAPSS data is excluded from Git and retrieved reproducibly—see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for citation and dependency notices.
