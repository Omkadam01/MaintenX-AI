# Deployment Guide (Free-Tier Single-Service Architecture)

## Status
- **Local single-service build (`frontend/dist` served by FastAPI):** **VERIFIED**.
- **Public Render deployment:** **NOT YET EXECUTED** (requires GitHub repo under `Omkadam01` + Render authorization).

## Recommended Free Hosting: Render (Single Docker Web Service)
Uses [Dockerfile](file:///C:/Users/Admin/.gemini/antigravity/scratch/maintenx-ai/Dockerfile) + [render.yaml](file:///C:/Users/Admin/.gemini/antigravity/scratch/maintenx-ai/render.yaml) + lean [requirements-prod.txt](file:///C:/Users/Admin/.gemini/antigravity/scratch/maintenx-ai/requirements-prod.txt) (excludes PyTorch, MLflow server, DVC, ONNX, notebooks, and plotting bloat to fit comfortably inside free-tier 512 MB RAM).

### Exact Steps Once `Omkadam01/MaintenX-AI` Is Pushed
1. Sign in to [Render](https://render.com) with GitHub account **`Omkadam01`**.
2. Click **New → Blueprint** (or **New → Web Service → Docker**) and select **`Omkadam01/MaintenX-AI`**.
3. Ensure **Plan = Free** (no credit card / no paid disk / no paid Postgres).
4. Verify environment variables match `render.yaml`:
   - `MAINTENX_ENV=production`
   - `MAINTENX_DEMO_MODE=true`
   - `PRIMARY_SUBSET=FD001`
   - `RATE_LIMIT_RPM=90`
5. Health check path: `/health`.
6. After deploy, open the generated `https://*.onrender.com` URL and verify `/health`, `/ready`, live predictions, replay, CSV rejection, and HTTP `403` on demo-blocked mutations.

### Free-Tier Caveats
- Services sleep after ~15 min of inactivity (expect ~30–60s cold start).
- Local SQLite (`data/maintenx.db`) is ephemeral and auto-seeds cleanly on every container restart.
