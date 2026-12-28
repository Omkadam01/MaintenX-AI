# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **MaintenX AI**, please do **not** open a public issue containing exploit details or secrets. Instead, contact the maintainer privately via GitHub Security Advisories on [`Omkadam01/MaintenX-AI`](https://github.com/Omkadam01/MaintenX-AI/security/advisories).

## Security Design & Scope

- **Public Demo Mode (`MAINTENX_DEMO_MODE=true`):** Disables all persistent mutation routes (`POST /api/v1/models/promote`, `POST /api/v1/alerts/{id}/acknowledge`, `POST /api/v1/maintenance`) with HTTP `403`.
- **Rate Limiting & Payload Bounds:** Sliding-window API limiter (`RATE_LIMIT_RPM`), `2 MB` request/upload cap, `500`-row CSV/batch cap, zero persistence for uploaded CSVs.
- **No Arbitrary Model Uploads:** Only server-side, SHA-256-verified artifacts are loaded.
- **Input Validation & Headers:** Strict Pydantic v2 finite-number validation (`math.isfinite`), SQLAlchemy parameterized ORM queries, HTML-escaped report exports, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`.
- **Not Certified Industrial Software:** MaintenX AI is a research/engineering decision-support prototype and must not be connected directly to physical control networks or actuators.

See full details in [docs/SECURITY_AND_DEMO_POLICY.md](docs/SECURITY_AND_DEMO_POLICY.md).
