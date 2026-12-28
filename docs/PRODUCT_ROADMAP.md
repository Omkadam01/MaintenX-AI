# Product Roadmap — MaintenX AI

Future stages below are **planned concepts only** — they are **not** currently implemented or validated.

## Stage A — Current Zero-Budget Digital Platform (`v2.1.0-rc1`)
- Validated benchmark use case: **NASA C-MAPSS FD001** turbofan degradation simulation.
- Active served model (`fd001-xgboost-v2.0.0`), offline temporal research leader (`gru_seq`, Kaggle T4 GPU).
- Engine-grouped 3-way split, causal vectorized NumPy features, independent split-conformal intervals, SHAP explainability, KS/PSI drift monitoring.
- Compatible CSV upload/validation (in-memory, rejects unrelated schemas), historical sensor replay, hypothetical What-If policy explorer, exportable CSV/HTML/JSON reports.
- Public read-only demo mode & single-service Docker/Render blueprint.

## Stage B — Future Physical Test Bench *(Not Implemented)*
- Low-cost edge controller (e.g., ESP32) with vibration (accelerometer), temperature, and current sensors.
- MQTT telemetry adapter sending real measured observations to REST/ingestion service.
- Controlled motor test bench with authentic run-to-degradation data collection.

## Stage C — Equipment-Specific Pilot *(Not Implemented)*
- Collaboration with a university lab or manufacturing partner for motor/pump/compressor/CNC data.
- Equipment-specific anomaly detection, retraining, and validation against real maintenance technician logs.

## Stage D — Potential Commercial Platform *(Not Implemented)*
- Multi-tenant auth/RBAC, persistent managed Postgres, OPC UA/industrial protocol connectors, SLAs, and commercial validation.
