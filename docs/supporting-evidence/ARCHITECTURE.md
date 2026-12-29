# System Architecture — MaintenX AI

```mermaid
flowchart LR
    subgraph Data["Data & Provenance"]
        RAW["NASA C-MAPSS (FD001-FD004)\nSHA-256 Verified"]
        SPLIT["Engine-Grouped Split\nsplit_FD001.json (0 overlap)"]
        FEAT["Causal Feature Pipeline\n153 features, train-only scaler"]
    end

    subgraph ML["Training & MLOps"]
        TRAIN["train.py\n6 RUL Models + XGB Risk + Conformal"]
        REG["Local Model Registry\nregistry_index.json + SHA-256"]
        MLF["Optional MLflow Tracking\n& dvc.yaml DAG"]
    end

    subgraph Serve["Backend Service (FastAPI)"]
        API["REST API v1\nValidation, Auth Boundary, CORS"]
        PRED["MaintenXPredictor\nReal Artifact Inference"]
        DRIFT["Drift Monitor\nKS-Test + PSI"]
        PROM["Prometheus /metrics"]
        DB[("SQLAlchemy DB\nSQLite Dev / Postgres Prod")]
    end

    subgraph UI["Frontend (React + TS)"]
        SPA["10-Page Operations Dashboard\nReplay, Performance, Drift, Alerts"]
    end

    RAW --> SPLIT --> FEAT --> TRAIN --> REG
    TRAIN --> MLF
    REG --> PRED
    API --> PRED
    API --> DRIFT
    API --> DB
    API --> PROM
    RAW -->|"No Future RUL"| API
    SPA <-->|"JSON REST"| API
```

## Design Principles

1. **Strict separation of concerns:** ML logic (`src/`), API/persistence (`backend/app/`), and UI (`frontend/src/`) are decoupled.
2. **Fail-safe serving:** If trained artifacts are missing, `/ready` and `/api/v1/predict/*` return HTTP `503` instead of fabricating predictions.
3. **Zero target leakage:** Replay and Asset Explorer read `test_FD001.txt` without ever attaching `RUL_FD001.txt`.
4. **Human-in-the-loop promotion:** Model promotion via `POST /api/v1/models/promote` records approver identity and rationale in `AuditEvent`.
