# Security & Public Demo Policy — MaintenX AI (`v2.1.0-rc1`)

## 1. Public Demo Mode (`MAINTENX_DEMO_MODE=true`)

When deployed publicly for recruiters or evaluators, MaintenX AI runs in **bounded read-only demo mode**:
- **Blocked Persistent Mutations (HTTP `403`):**
  - `POST /api/v1/models/promote`
  - `POST /api/v1/alerts/{alert_id}/acknowledge`
  - `POST /api/v1/maintenance`
- **Allowed Bounded Stateless Operations:**
  - Viewing fleet, asset explorer, historical replay, model performance, SHAP explainability, monitoring, drift reports, audit trail, and exporting CSV/HTML reports.
  - Running in-memory RUL inference (`POST /api/v1/predict/rul`, `batch <= 500`) and in-memory CSV validation (`POST /api/v1/ingest/validate`, max 2 MB / 500 rows, **`persisted: false`**).

## 2. Hardening Controls

- **Backend-enforced authorization:** Demo mode and optional `MAINTENX_API_KEY` are enforced strictly on FastAPI routes (never only hidden in React).
- **Rate limiting:** In-memory sliding-window limiter (`RATE_LIMIT_RPM`, default `120` local / `90` Render demo -> HTTP `429`).
- **Payload & upload bounds:** `MAX_REQUEST_BYTES=2 MB` (HTTP `413`), `MAX_UPLOAD_BYTES=2 MB`, `MAX_BATCH_SIZE=500`, `MAX_CSV_ROWS=500`.
- **Safe deserialization:** Users cannot upload model binaries (pickle/joblib/ONNX). Only server-side, SHA-256-verified artifacts are loaded.
- **Injection & XSS hygiene:** Parameterized SQLAlchemy 2.0 ORM queries; HTML report output escaped via `html.escape()`; Pydantic v2 finite-number validation (`math.isfinite`).
- **Security headers:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`.
- **Container hygiene:** Non-root `maintenx` user in `Dockerfile`.
- **Secret scanning:** `scripts/secret_scan.py` verified **0 findings** across 110 text files.

## 3. Remaining Risks & Pre-Commercial Requirements

- Add OIDC/JWT multi-user auth and RBAC before any multi-tenant/enterprise deployment.
- Terminate TLS at reverse proxy / hosting ingress (provided automatically by Render HTTPS).
- Replace in-memory rate limiter with Redis/gateway rate limiting when scaling beyond a single replica.
- Free-tier SQLite filesystem is ephemeral across container restarts (by design, demo auto-seeds cleanly on startup).
