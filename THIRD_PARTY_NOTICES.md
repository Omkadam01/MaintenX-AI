# Third-Party Notices & Dataset Provenance

The MIT License in `LICENSE` applies **solely to the original software and documentation authored for MaintenX AI** (`Copyright (c) 2026 Om Kiran Kadam`). It does **not** relicense externally sourced datasets, third-party libraries, or dependencies listed below.

## 1. External Benchmark Dataset (Not Redistributed in This Repository)

- **Dataset:** NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) Turbofan Engine Degradation Simulation Dataset (`FD001`–`FD004`).
- **Status in Git:** **Excluded** from repository tracking via `.gitignore`. Retrieved reproducibly via `python -m src.data.acquire` and integrity-checked against `data/manifests/dataset_provenance.json`.
- **Origin / Usage Conditions:** NASA Open Data / Public Domain for research and educational use.
- **Required Citation:**
  > Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). *Damage propagation modeling for aircraft engine run-to-failure simulation.* International Conference on Prognostics and Health Management (PHM 2008), IEEE.

## 2. Trained Model Artifacts

- Model binaries bundled in `models/artifacts/` (`xgboost.joblib`, `mlp_neural.joblib`, `mlp_neural.onnx`, `gru_seq_fd001.pt`, `cnn1d_seq_fd001.pt`, `failure_risk_xgb.joblib`) were trained exclusively on the NASA C-MAPSS FD001 simulation dataset for research and demonstration purposes. They are not certified for physical aerospace or industrial control systems.

## 3. Open-Source Software Libraries

- **Backend / ML:** NumPy (BSD-3-Clause), pandas (BSD-3-Clause), SciPy (BSD-3-Clause), scikit-learn (BSD-3-Clause), XGBoost (Apache-2.0), LightGBM (MIT), PyTorch (BSD-3-Clause, optional training only), SHAP (MIT), MLflow (Apache-2.0, dev/tracking), DVC (Apache-2.0, dev/pipeline), ONNX / ONNX Runtime / skl2onnx (Apache-2.0 / MIT, optional benchmark), FastAPI (MIT), Uvicorn (BSD-3-Clause), Pydantic (MIT), SQLAlchemy (MIT), prometheus-client (Apache-2.0), pytest (MIT), Ruff (MIT).
- **Frontend:** React (MIT), TypeScript (Apache-2.0), Tailwind CSS (MIT), Recharts (MIT), Lucide Icons (ISC), Vite (MIT).
- **Container / Infrastructure:** Python (PSF License), Node.js (MIT), PostgreSQL (PostgreSQL License), Nginx (2-Clause BSD).
