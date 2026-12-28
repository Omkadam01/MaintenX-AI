# MaintenX AI — Single-Service Multi-Stage Production Dockerfile (Render Free-Tier Ready)
# Stage 1: Build compiled React + TypeScript + Tailwind frontend
FROM node:22-alpine AS frontend-build
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci || npm install
COPY frontend/ ./
RUN npm run build

# Stage 2: Lean Python FastAPI runtime serving API + SPA on same origin
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MAINTENX_ENV=production \
    MAINTENX_DEMO_MODE=true \
    FRONTEND_DIST_DIR=/app/frontend/dist \
    PORT=8000

WORKDIR /app
RUN groupadd -r maintenx && useradd -r -g maintenx maintenx

COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

COPY --chown=maintenx:maintenx backend ./backend
COPY --chown=maintenx:maintenx src ./src
COPY --chown=maintenx:maintenx configs ./configs
COPY --chown=maintenx:maintenx models/registry ./models/registry
COPY --chown=maintenx:maintenx models/artifacts/FD001_phase2 ./models/artifacts/FD001_phase2
COPY --chown=maintenx:maintenx artifacts/eda ./artifacts/eda
COPY --chown=maintenx:maintenx artifacts/evaluation ./artifacts/evaluation
COPY --chown=maintenx:maintenx artifacts/explainability ./artifacts/explainability
COPY --chown=maintenx:maintenx benchmarks ./benchmarks
COPY --chown=maintenx:maintenx data/manifests ./data/manifests
COPY --from=frontend-build --chown=maintenx:maintenx /frontend/dist ./frontend/dist

RUN mkdir -p /app/data/raw && chown -R maintenx:maintenx /app/data
USER maintenx

# Acquire public-domain NASA C-MAPSS FD001 at image build time so clean cloud
# deployments (e.g., Render free tier) never boot with an empty demo dashboard.
RUN python -m src.data.acquire --subsets FD001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health')" || exit 1

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
