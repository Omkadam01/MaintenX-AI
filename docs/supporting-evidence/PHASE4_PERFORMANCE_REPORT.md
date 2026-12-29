# Phase 4 Performance Report — MaintenX AI

Source artifact: `benchmarks/phase4_performance_report.json`  
Hardware: Windows 11 (10.0.26300), Intel Core i5-8350U (8 logical threads), Python 3.13.0, CPU-only.

## Before vs. After (End-to-End Serving Optimization)

| Metric | Previous Baseline (Phase 2/3) | Phase 4 Measured | Improvement | Conditions |
|---|---:|---:|---:|---|
| End-to-end HTTP `POST /api/v1/predict/rul` median | `~190–300 ms` (pandas FE) | **`31.70 ms`** | **~6×–9× faster** | 5 warmup / 40 timed, 25-cyc history, Pydantic + SQLite commit |
| End-to-end HTTP `POST /api/v1/predict/rul` P95 | `~300+ ms` | **`44.55 ms`** | **4.5× below 200 ms target** | Same conditions |
| Server-reported inference median / P95 | `68.79 ms` (pipeline) | **`18.08 ms` / `27.62 ms`** | **3.8× faster** | `fd001-xgboost-v2.0.0` + `transform_dataframe_fast` |
| Feature-engineering numeric parity | reference (pandas) | **`max \|diff\| = 5.96e-07`** | **Equivalent** | Shift-centered `x - x[0]` |
| Causal future-mutation check | `0.00e+00` | **`0.00e+00`** | **Strictly causal** | Bit-identical past cycles |
| Cold-start FastAPI + model load | — | **`57.11 ms`** | Lightweight | Single-service startup |
| Process RSS memory (`before → after`) | `203.42 → 241.42 MB` | **`192.33 → 204.18 MB` (`+11.85 MB`)** | Fits 512 MB free tier | `fd001-xgboost-v2.0.0` (`594.14 KB`) |
| `GET /api/v1/assets` payload | — | **`36,933 bytes` (`36.1 KB`)** | Compact | 100 assets JSON |
| Frontend bundle (`npm run build`) | `623.96 KB` JS | **`636.30 KB` JS (`175.00 KB` gzip)**, **`20.67 KB` CSS (`4.21 KB` gzip)** | +12 KB for 2 new workflows | Vite production build |
