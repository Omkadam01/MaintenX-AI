# Security Review & Controls

## Implemented Controls

- **Environment-based configuration:** All runtime settings loaded via environment variables in `backend/app/core/config.py`; `.env.example` contains safe template values only.
- **No hardcoded secrets or committed data:** `.gitignore` blocks `.env`, keys, raw datasets, local SQLite databases, and `mlruns/`.
- **Optional API key boundary:** Mutating endpoints (`POST /api/v1/models/promote`, `POST /api/v1/alerts/{id}/acknowledge`, `POST /api/v1/maintenance`) enforce `X-API-Key` when `MAINTENX_API_KEY` is configured.
- **Strict input validation:** Pydantic v2 schemas validate every sensor column as finite floats (`math.isfinite`), reject NaN/Inf/missing fields with HTTP 422, and enforce `MAX_BATCH_SIZE=500`.
- **Request-size limits & security headers:** Middleware enforces `MAX_REQUEST_BYTES` (2 MB default -> HTTP 413) and attaches `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.
- **Restricted CORS:** Allowed origins explicitly configured via `CORS_ORIGINS` (no wildcard `*` credentials).
- **Parameterized database queries:** All operational queries use SQLAlchemy 2.0 ORM bindings (zero raw SQL string interpolation).
- **Non-root container:** `Dockerfile.backend` creates and runs as the unprivileged `maintenx` user.
- **Safe error handling:** Inference/validation errors return structured JSON without leaking stack traces or internal filesystem credentials.

## Remaining Limitations Before Public Deployment

- Add full user authentication/RBAC (e.g., OIDC/JWT) before multi-user external exposure.
- Terminate TLS at a reverse proxy (Caddy/Nginx/cloud ingress).
- Enforce rate limiting at the ingress/gateway layer in addition to `MAX_BATCH_SIZE`.
- Run `pip-audit` / `npm audit` and `gitleaks` in CI once deployed to a networked runner.
