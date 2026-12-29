# MaintenX AI — Demo Video Script & Storyboard (3–4 Minutes)

> **Status:** Script & storyboard prepared. Video has not been recorded yet (no YouTube URL created).

## Opening Animation Concept (0:00–0:10)
- Dark navy canvas (`#070b14`). The precision M/X monogram draws in crisp slate strokes, then the teal diagnostic waveform pulses once from left to right. Subtitle fades in: **"MaintenX AI — Industrial Asset Intelligence"**.

## Scene-by-Scene Narration

| Time | Screen Action | Narration |
|---|---|---|
| 0:10–0:35 | Slide 2–3 / Operations Overview (`https://maintenx-ai.onrender.com/`) | "Industrial equipment degrades gradually, yet traditional scheduled maintenance either wastes effort or misses late-stage wear. MaintenX AI is an open-source predictive maintenance platform built on NASA C-MAPSS FD001." |
| 0:35–1:05 | Operations Overview + Asset Explorer | "Here are 100 turbofan trajectories scored live by our active `fd001-xgboost-v2.0.0` model—showing estimated Remaining Useful Life, independent split-conformal intervals, and failure-risk scores." |
| 1:05–1:40 | Sensor Replay (click Start) | "Sensor Replay streams recorded test cycles sequentially with zero future RUL exposure—clearly labeled as historical dataset replay." |
| 1:40–2:15 | Data Ingestion (load sample CSV → validate → reject bad CSV) | "Users can upload CSV files. Compatible C-MAPSS schemas receive in-memory inference with zero persistence, while unrelated machinery schemas are safely rejected." |
| 2:15–2:45 | Model Performance + Explainability | "Under a strict 3-way 70/15/15 engine-grouped split, XGBoost achieves 15.09 selection-validation RMSE and serves live in 31.7 ms median HTTP latency after an 18.5× NumPy feature optimization. Our offline Kaggle T4 GRU reached 14.08 historical test RMSE." |
| 2:45–3:15 | Monitoring & Drift + Public Demo Mode | "Bonferroni-calibrated KS/PSI drift detection reports 0 critical false alerts on natural folds. In public demo mode, all persistent mutations are blocked server-side with HTTP 403." |
| 3:15–3:35 | Closing Screen | "MaintenX AI is MIT-licensed and open source on GitHub (`github.com/Omkadam01/MaintenX-AI`) and live on Render (`maintenx-ai.onrender.com`)." |
