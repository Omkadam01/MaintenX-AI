# Deployment Guide

## Status

No public deployment has been published or verified (per project constraint requiring explicit approval). All deployment configurations are prepared and documented below.

## Option 1: Local Windows / Linux Development (Zero Paid Services)

```powershell
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
cd frontend && npm install && npm run dev
```
Uses SQLite (`data/maintenx.db`) automatically.

## Option 2: Docker Compose (PostgreSQL + FastAPI + Nginx React)

```bash
cp .env.example .env
# Set a strong POSTGRES_PASSWORD and optional MAINTENX_API_KEY
docker compose up --build -d
```

## Option 3: Free/Low-Cost Hosting Options

- **Backend:** Render Free Web Service, Railway Starter, or Hugging Face Spaces (Docker SDK). Note cold starts and ~512 MB RAM limits — our `mlp_neural` artifact is only `244 KB` and fits comfortably!
- **Frontend:** Vercel or Netlify (free tier, build `frontend/dist`, set `VITE_API_BASE_URL`).
- **Database:** Supabase/Neon free PostgreSQL tier (`DATABASE_URL=postgresql+psycopg2://...`).
- **Optional GPU Training:** Google Colab or Kaggle Notebooks (free T4 GPU) running `python -m src.models.train_torch_seq --arch cnn1d`.
