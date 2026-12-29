<p align="center">
  <img src="docs/assets/maintenx-logo-dark.svg" alt="MaintenX AI" width="340" />
</p>

<p align="center">
  <strong>Industrial Asset Intelligence &amp; Predictive Maintenance Platform</strong><br/>
  <a href="https://maintenx-ai.onrender.com/">Live Demo (Render Free Tier)</a> ·
  <a href="https://drive.google.com/file/d/1tL-c51d3oU3cQYjIGvxCTMBoGKHMHoK4/view?usp=drive_link">Demo Video (Google Drive)</a> ·
  <a href="docs/MaintenX-AI-Technical-Report.pdf">Technical Report (PDF)</a> ·
  <a href="docs/MaintenX-AI-Presentation.pptx">Presentation (PPTX)</a>
</p>

<p align="center">
  <a href="https://github.com/Omkadam01/MaintenX-AI/actions/workflows/ci.yml"><img src="https://github.com/Omkadam01/MaintenX-AI/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/Omkadam01/MaintenX-AI/releases/tag/v2.1.0"><img src="https://img.shields.io/badge/Release-v2.1.0-0d9488.svg" alt="Release v2.1.0" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0f766e.svg" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Python-3.12%2B-334155.svg" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/React%20%2B%20TypeScript-Vite-0d9488.svg" alt="React TypeScript" />
</p>

> **Scope & Safety Notice:** MaintenX AI is an open-source engineering decision-support prototype trained on simulated **NASA C-MAPSS** turbofan degradation data (`FD001`). It is **not** a certified industrial control system, has not been validated on unrelated machinery, and must not automatically control physical equipment.

---

## Cinematic Product Demonstration

<p align="center">
  <a href="https://drive.google.com/file/d/1tL-c51d3oU3cQYjIGvxCTMBoGKHMHoK4/view?usp=drive_link">
    <img src="docs/demo/MaintenX-AI-Thumbnail.png" alt="Watch MaintenX AI Cinematic Demo Video" width="760" />
  </a>
</p>

<p align="center">
  <strong><a href="https://drive.google.com/file/d/1tL-c51d3oU3cQYjIGvxCTMBoGKHMHoK4/view?usp=drive_link">Watch on Google Drive (4:04 · 1080p)</a></strong> ·
  <a href="https://github.com/Omkadam01/MaintenX-AI/releases/download/v2.1.0/MaintenX-AI-Cinematic-Demo.mp4">Download MP4 from GitHub Release (21.57 MB)</a> ·
  <a href="docs/demo/MaintenX-AI-Subtitles.srt">English Subtitles (SRT)</a> ·
  <a href="docs/demo/ATTRIBUTION.md">Attribution</a>
</p>

Features genuine moving screen recordings of live RUL inference, real-time Sensor Replay (`Engine 92 → Cycle 128/150`), CSV validation &amp; in-memory inference, What-If policy sliders, SHAP explainability, and model performance monitoring.

---

## Key Verified Results (`v2.1.0` — 3-Way Split `70 / 15 / 15`, `0` Overlap)

| Role | Model | Sel-Val RMSE (obs) | Cal RMSE (obs) | Historical Test RMSE (cap 125) | Historical Test RMSE (uncap) |
|---|---|---:|---:|---:|---:|
| **Active Served Champion** | **`fd001-xgboost-v2.0.0`** | **15.09** | **17.43** | **15.83** | 17.07 |
| **Offline Research Leader** | `gru_seq` *(Kaggle T4 GPU)* | **13.82** | **14.70** | **14.08** | **15.23** |
| Baseline | `baseline_ridge` | 15.42 | 18.90 | 17.41 | 18.65 |
| Baseline | `baseline_median` | 45.14 | 44.27 | 49.20 | 49.82 |

> **Test-Set Reuse Disclosure:** The official `FD001` test partition (100 engines) was previously observed in Phase 1. Phase 2/3 test metrics are historical benchmark comparisons, not a newly unseen blind test set.

- **Inference Pipeline Optimization:** Shift-centered vectorized NumPy (`src/features/engineering_fast.py`, `max |diff| = 5.96e-07`, causal diff `0.00e+00`) delivered an **`18.52×` local pipeline speedup** (`272.56 ms → 14.71 ms`) and **`31.70 ms` median / `44.55 ms` P95** local HTTP `POST /api/v1/predict/rul` latency (25-cycle history + SQLite).
- **Uncertainty & Failure Risk:** Independent 90% split-conformal intervals (`±31.53 cyc` XGBoost, `±25.06 cyc` GRU with `92%` test coverage) plus a separate `XGBClassifier` risk model (`≤30 cyc`: Test ROC-AUC **`0.988`**, F1 **`0.870`**).
- **MLOps, Explainability & Drift:** MLflow 3.19 tracking/registry/rollback, reproducible local DVC pipeline (`dvc.yaml` + `dvc.lock`), SHAP TreeExplainer on active `fd001-xgboost-v2.0.0`, and Bonferroni-calibrated KS/PSI drift monitoring (`0/5` natural critical false alerts).
- **Security & Public Demo Lockdown:** `MAINTENX_DEMO_MODE=true` blocks all persistent mutations (`HTTP 403`), sliding-window rate limiter (`90 RPM`), zero-persistence CSV validation, and `0` exposed secrets.

---

## Architecture Overview

```text
NASA C-MAPSS FD001 (26 cols, SHA-256 verified)
  → Schema & Chronology Validation (in-memory CSV / replay / API)
  → Causal Vectorized NumPy Feature Engineering (153 features, zero future leakage)
  → Active XGBoost RUL Champion (fd001-xgboost-v2.0.0) + XGBClassifier Risk Model
  → Split-Conformal Uncertainty (±31.53 cyc) + SHAP TreeExplainer + KS/PSI Drift
  → FastAPI Backend (REST + SQLAlchemy + Prometheus /metrics)
  → React + TypeScript + Vite SPA (12 workflows, dark/light industrial UI)
```

Offline temporal deep learning (`gru_seq`, `cnn1d_seq`) was trained reproducibly on Kaggle T4 GPU and is explicitly separated from the lightweight CPU serving runtime.

---

## Quickstart

### Local Development (CPU-only)
```bash
pip install -r requirements.txt
python -m src.data.acquire --subsets FD001
python -m pytest tests/ -v
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Frontend (separate terminal)
cd frontend && npm install && npm run dev
```

### Single-Service Docker (Matches Render Free Tier)
```bash
docker build -t maintenx-ai .
docker run -p 8000:8000 maintenx-ai
```

---

## Documentation & Deliverables

- **[Technical Report (PDF)](docs/MaintenX-AI-Technical-Report.pdf)** · [Editable Source (MD)](docs/MaintenX-AI-Technical-Report.md)
- **[Project Presentation (PPTX)](docs/MaintenX-AI-Presentation.pptx)** · [Slides (PDF)](docs/MaintenX-AI-Presentation.pdf)
- **[Cinematic Demo Video (MP4 — v2.1.0 Release)](https://github.com/Omkadam01/MaintenX-AI/releases/download/v2.1.0/MaintenX-AI-Cinematic-Demo.mp4)** · [Subtitles (SRT)](docs/demo/MaintenX-AI-Subtitles.srt) · [Attribution](docs/demo/ATTRIBUTION.md)
- **[Supporting Evidence Archive](docs/supporting-evidence/)** (architecture, limitations, roadmap, security policy, phase audits, demo script)
- **[Dataset Provenance](data/manifests/dataset_provenance.json)** · **[Changelog](CHANGELOG.md)** · **[Security Policy](SECURITY.md)** · **[Contributing](CONTRIBUTING.md)** · **[Third-Party Notices](THIRD_PARTY_NOTICES.md)**

---

## Scientific Limitations

- Trained and evaluated exclusively on **simulated NASA C-MAPSS FD001** turbofan run-to-failure data; not validated on physical motors, pumps, bearings, or live plant telemetry.
- Official `FD001` test metrics represent historical benchmark comparisons across research phases rather than a blind final holdout.
- Observation-level split-conformal intervals assume exchangeability, which can be affected by within-engine temporal dependence and operating-condition shifts.
- Local inference benchmarks (`31.70 ms` median HTTP) are distinct from free-tier cloud cold-start/runtime latency on Render (`512 MB` RAM, spins down when idle).

## License

Original MaintenX AI software is licensed under the **[MIT License](LICENSE)** (`Copyright (c) 2026 Om Kiran Kadam`).  
NASA C-MAPSS raw data is excluded from Git and retrieved reproducibly—see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for citation and third-party notices.
