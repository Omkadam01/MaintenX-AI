# Data Licenses & Citations

## Primary Dataset: NASA C-MAPSS

- **Dataset Name:** Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) Turbofan Engine Degradation Simulation Dataset
- **Subsets Acquired:** FD001, FD002, FD003, FD004
- **Official NASA Sources:**
  - https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
  - https://c3.ndc.nasa.gov/dashlink/resources/139/
- **Mirror Used for Automated Retrieval:** `https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData` (verified canonical file sizes and SHA-256 recorded in `data/manifests/dataset_provenance.json`).
- **Usage Conditions:** NASA Open Data / Public Domain educational and research use.
- **Required Citation:**
  > Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). *Damage propagation modeling for aircraft engine run-to-failure simulation.* International Conference on Prognostics and Health Management (PHM 2008), IEEE.

## Software Dependencies (Open-Source)

- Python ecosystem: NumPy, pandas, SciPy, scikit-learn (BSD-3-Clause), XGBoost (Apache-2.0), LightGBM (MIT), SHAP (MIT), FastAPI (MIT), Uvicorn (BSD-3-Clause), Pydantic (MIT), SQLAlchemy (MIT), Matplotlib/Seaborn (PSF/BSD), pytest (MIT), prometheus-client (Apache-2.0).
- Frontend ecosystem: React (MIT), TypeScript (Apache-2.0), Tailwind CSS (MIT), Recharts (MIT), Lucide Icons (ISC), Vite (MIT).
- Infrastructure: Docker/PostgreSQL (PostgreSQL License) for optional containerized deployment.

## Project License Status

No distribution license has been selected yet pending developer (Om Kiran Kadam) preference confirmation.
