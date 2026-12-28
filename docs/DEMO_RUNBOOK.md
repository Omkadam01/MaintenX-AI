# Demo Runbook (5-Minute Walkthrough)

1. Start API: `uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`
2. Open Swagger UI: `http://127.0.0.1:8000/docs` — verify `/health` and `/ready` show `fd001-mlp_neural-v1.0.0`.
3. Start frontend (in a Node.js 20+ environment): `cd frontend && npm install && npm run dev` -> `http://localhost:5173`.
4. **Fleet Overview:** Show 100 real NASA C-MAPSS engines seeded into the DB with live model-predicted health distribution.
5. **Sensor Replay:** Pick an engine, click **Start / Resume**, emphasize the explicit **Simulation / Historical Dataset Replay** banner and zero future RUL exposure.
6. **Model Performance:** Walk through why `mlp_neural` was selected on validation RMSE (`15.85`) without peeking at official test (`xgboost` achieved `15.07` / NASA `397.4`).
7. **Explainability & Conformal Intervals:** Explain split-conformal ±`27.53` cycles (92.0% empirical test coverage) and interpretation caveats.
8. **Monitoring & Drift:** Show the unshifted vs. intentionally shifted (+2.5σ) drift verification report and the CPU latency benchmark (`0.124 ms` single-record median).
9. **Alerts & Maintenance:** Acknowledge an alert, create an inspection work order, and export the consolidated JSON report.
