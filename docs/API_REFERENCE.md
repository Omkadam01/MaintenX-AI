# API Reference (FastAPI v1)

Interactive OpenAPI docs available at `http://localhost:8000/docs` when running the server.

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe (service name, version, UTC timestamp) |
| `GET` | `/ready` | Readiness probe (`200` when active model loaded, `503` otherwise) |
| `GET` | `/metrics` | Prometheus text exposition format metrics |
| `GET` | `/api/v1/assets` | Fleet summary & list of monitored assets |
| `GET` | `/api/v1/assets/{asset_id}` | Asset details, sensor history, predictions, alerts |
| `GET` | `/api/v1/replay/engines/{unit_nr}` | Real C-MAPSS test trajectory (NO future RUL target exposed) |
| `POST` | `/api/v1/predict/rul` | Single-record RUL + conformal interval + failure-risk inference |
| `POST` | `/api/v1/predict/batch` | Batch inference (max 500 rows) |
| `GET` | `/api/v1/models` | Registered models & full FD001 experiment comparison |
| `GET` | `/api/v1/models/active` | Active serving model metadata & SHA-256 provenance |
| `POST` | `/api/v1/models/promote` | Human-approved model promotion & live reload (optional `X-API-Key`) |
| `GET` | `/api/v1/monitoring` | Latency stats, recent prediction distribution, drift & benchmark reports |
| `POST` | `/api/v1/monitoring/drift-check` | Run KS-test + PSI drift check on supplied sensor batch |
| `GET` | `/api/v1/alerts` | List alerts (optional `?status=open`) |
| `POST` | `/api/v1/alerts/{alert_id}/acknowledge` | Acknowledge alert (audited; optional `X-API-Key`) |
| `GET` | `/api/v1/maintenance` | List maintenance work orders |
| `POST` | `/api/v1/maintenance` | Create maintenance work order (audited; optional `X-API-Key`) |
| `GET` | `/api/v1/explainability` | Feature importance / SHAP summary & limitations |
| `GET` | `/api/v1/reports` | Consolidated provenance, EDA, experiment, alert summary |
| `GET` | `/api/v1/audit` | Immutable audit event log |
