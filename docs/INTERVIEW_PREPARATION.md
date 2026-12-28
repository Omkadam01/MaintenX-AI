# Technical Interview Preparation Guide — MaintenX AI (32 Questions & Answers)

All answers reflect the **actual implemented code and measured results** in this repository.

### 1. Why did you choose predictive maintenance for your portfolio?
Combining my Diploma in Mechatronics Engineering with my B.Tech in AI & Data Science, predictive maintenance bridges physical degradation mechanics (thermal/pressure wear) with time-series ML, MLOps, and full-stack software engineering — directly targeting AI/ML Engineer roles.

### 2. What dataset did you use and why NASA C-MAPSS?
NASA C-MAPSS (Saxena et al., 2008) is the canonical public benchmark for turbofan engine run-to-failure simulation. We acquired all 4 subsets (FD001–FD004) with SHA-256 checksum provenance in `data/manifests/dataset_provenance.json` and used **FD001** (100 train engines / 20,631 rows, 100 test engines / 13,096 rows) as the primary benchmark.

### 3. Why is random row-level splitting wrong for C-MAPSS?
Adjacent cycles of the same engine are strongly autocorrelated. Random row splitting leaks future/neighboring readings of the same engine into both train and validation sets, inflating validation metrics dramatically. We used **engine-grouped splitting stratified by lifespan quartile** (80 train / 20 val engines, **0 overlap**).

### 4. How did you verify zero engine overlap programmatically?
`src/data/split.py` asserts an empty intersection between `train_units` and `val_units` and writes `engine_overlap_count: 0` into `data/manifests/split_FD001.json`. This is re-verified by `test_engine_grouped_split_has_zero_overlap`.

### 5. Why do you cap RUL at 125 cycles?
Early in an engine's life, sensor readings remain relatively flat (healthy regime with little observable degradation signal). Piecewise-linear capping (`min(125, T_u - t)`) prevents models from wasting capacity predicting noisy differences between 220 and 240 remaining cycles.

### 6. How did you prevent target leakage in feature engineering?
`TabularFeaturePipeline` enforces three guards: (1) rolling means/stds, lag deltas, and EWM are computed strictly backward per `unit_nr`; (2) constant-column drops (7 cols) and `StandardScaler` fit ONLY on the 80 dev-train engines; (3) `FORBIDDEN_FEATURE_COLS` blocks `rul`, `rul_uncapped`, `max_cycle`, etc.

### 7. How did you prove your rolling features are strictly causal?
Our unit test `test_causal_features_never_depend_on_future_cycles` adds `+99,999` to all sensor values for `cycle > 10` on engine 1 and asserts that all engineered features for `cycle <= 10` are **bit-for-bit identical** (`atol=0.0, rtol=0.0`).

### 8. Why did you drop 7 raw columns on FD001?
On the FD001 dev-train split, `op_setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, and `sensor_19` have zero variance (single operating condition). Keeping them adds no information and risks divide-by-zero issues during scaling.

### 9. Why did you select `mlp_neural` instead of `xgboost` even though `xgboost` had lower test RMSE?
Strict scientific integrity! Model selection was performed **exclusively on validation RMSE** (`mlp_neural`: 15.85 vs `lightgbm`: 16.19 vs `xgboost`: 16.24). Looking at the official held-out test set (`xgboost`: 15.07, NASA 397.4 vs `mlp_neural`: 15.85, NASA 662.9) and swapping models afterwards would constitute test-set leakage. We report both honestly and flag `xgboost` as a candidate for an asymmetric-loss validation criterion.

### 10. What does multi-seed stability tell you about `mlp_neural`?
Across seeds `[42, 123, 2026]`, `mlp_neural` validation RMSE was `16.272 ± 0.412` cycles — showing non-trivial sensitivity to random initialization, which is why comparing single-seed point estimates alone can be misleading.

### 11. What is the NASA/PHM 2008 asymmetric scoring function?
With error $d_i = \hat{y}_i - y_i$, early predictions ($d_i < 0$) incur $e^{-d_i/13}-1$, while late predictions ($d_i \ge 0$) incur $e^{d_i/10}-1$. Over-estimating remaining life risks unexpected failure, so it is penalized exponentially harsher.

### 12. How did your champion perform in the critical `0–30` cycle zone?
On the 25 official test engines with true RUL ≤ 30 cycles, `fd001-mlp_neural-v1.0.0` achieved **MAE 5.23 cycles** and **RMSE 7.02 cycles** (bias +1.35 cycles) — much tighter than mid-life `61–90` cycles (MAE 18.77).

### 13. Why build a separate Failure-Risk Classifier (Task B)?
Regression point estimates do not directly quantify classification trade-offs like false-alert vs. missed-alert rates. Our separate `XGBClassifier` (horizon ≤ 30 cycles, class-weighted, val-selected threshold `0.92`) achieved Val F1 `0.868`, Test F1 `0.818`, and Test ROC-AUC `0.990`.

### 14. Why warn users not to interpret the risk score as a guaranteed probability?
Under finite samples, class weighting (`scale_pos_weight`), and potential distribution shift, tree classifier outputs can be miscalibrated. We label it transparently as a decision-support risk score rather than a guaranteed physical failure probability.

### 15. How do split-conformal prediction intervals work in MaintenX AI?
We compute absolute residuals $|y - \hat{y}|$ on the 20 validation engines and take the finite-sample quantile at $\lceil (n+1)(1-\alpha) \rceil / n$ for $\alpha=0.10$. That gave ±**27.53 cycles**, achieving **90.0%** empirical validation coverage and **92.0%** official test coverage.

### 16. When do conformal coverage guarantees break down?
Split conformal guarantees marginal coverage only under **exchangeability**. Engine degradation time series are temporally correlated and real fleets experience distribution shift, so coverage should be monitored empirically rather than assumed.

### 17. Why did your first drift test flag critical drift on an unshifted slice?
When we sliced the first 1,000 contiguous rows of validation data (only ~5 engines), natural unit-to-unit offsets triggered 2 false-positive critical drifts! Switching to a random cross-engine sample across all 20 validation engines eliminated critical false positives (`crit=0, warn=4`), while the intentionally shifted (+2.5σ) scenario cleanly triggered `critical_drift (crit=3, warn=4)`.

### 18. What is the difference between input drift, prediction drift, and performance degradation?
Input drift measures shift in sensor distributions (KS/PSI). Prediction drift measures shift in output RUL distributions. **Confirmed performance degradation** requires delayed ground-truth end-of-life labels — drift alone does not prove accuracy dropped.

### 19. How does your model registry prevent unapproved production changes?
`POST /api/v1/models/promote` requires explicit `approved_by` and `reason` fields, updates `models/registry/registry_index.json`, reloads the live predictor, and logs an immutable `AuditEvent` in the database.

### 20. What happens if trained model artifacts are missing when the API starts?
`MaintenXPredictor.is_ready` is `False`, `/ready` returns HTTP `503`, `/metrics` reports `maintenx_model_ready 0`, and `/api/v1/predict/*` returns HTTP `503` instead of fabricating placeholder predictions.

### 21. How do you ensure Sensor Replay does not cheat?
The replay endpoint (`GET /api/v1/replay/engines/{unit_nr}`) reads exclusively from `test_FD001.txt` and **never loads `RUL_FD001.txt`**. The UI prominently labels it **Simulation / Historical Dataset Replay**.

### 22. Why did you choose SQLite for dev and PostgreSQL for Docker?
SQLAlchemy 2.0 ORM provides identical parameterized schemas (`assets`, `prediction_audits`, `alerts`, `maintenance_records`, `audit_events`) across zero-infra local Windows dev (`sqlite:///./data/maintenx.db`) and containerized production (`postgres:16-alpine`).

### 23. Why not store large model binaries inside PostgreSQL?
Operational DB tables bloat backups and slow replication. We store model binaries on artifact storage (`models/artifacts/`) and persist only version IDs, paths, metrics, and SHA-256 checksums in metadata/registry files.

### 24. What inference performance did you actually measure?
On an Intel i5-8350U (CPU-only, 15 warm-up runs, 150 timed runs), `fd001-mlp_neural-v1.0.0` (244.44 KB) achieved **0.1241 ms** single-record median latency (P95 `0.2217 ms`), **233,662 rec/s** at batch 64, and **354,227 rec/s** at batch 256.

### 25. Why wasn't PyTorch used in the main benchmark on this Windows machine?
PyTorch `2.12.1` failed on this host with `OSError: [WinError 1114]` (`c10.dll` initialization failure). Rather than blocking or hiding it, we trained a CPU-friendly sklearn `MLPRegressor` in the core pipeline and provided `src/models/train_torch_seq.py` (1D-CNN/GRU) for Linux Docker, Colab, or Kaggle.

### 26. How do you expose operational monitoring metrics?
`prometheus_client` exports `/metrics` with `maintenx_http_requests_total`, `maintenx_predictions_total`, `maintenx_inference_errors_total`, `maintenx_validation_errors_total`, `maintenx_inference_latency_ms` histogram, and `maintenx_model_ready`.

### 27. What input validation and API security controls are implemented?
Pydantic v2 finite-number validation (`math.isfinite`), NaN/Inf/missing rejection (HTTP 422), `MAX_BATCH_SIZE=500`, 2 MB payload middleware (HTTP 413), restricted CORS, security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`), optional `X-API-Key` header on mutating routes, parameterized SQLAlchemy queries, and non-root Docker user.

### 28. What would you improve before deploying to a real factory?
Add OIDC/JWT auth & RBAC, TLS termination, multi-regime normalization for FD002/FD004, real-time ingestion (MQTT/Kafka) if telemetry rates justify it, and on-site shadow-mode validation against actual maintenance logs before trusting predictions.

### 29. Why compare against `baseline_median` and `baseline_ridge`?
Strong ML engineering establishes simple baselines first. On FD001, `baseline_ridge` already reaches Val RMSE `16.46` (vs `baseline_median` `45.06`) in `0.04s` — proving how much of the gain comes from **good causal feature engineering** rather than model complexity alone.

### 30. How big are the model artifacts and why does that matter?
`baseline_ridge` is `1.13 KB`, `mlp_neural` is `244.44 KB`, `xgboost` is `596.4 KB`, `lightgbm` is `629.36 KB`, and `random_forest` is `15,209.6 KB`. For edge or low-RAM container serving, `mlp_neural` and `xgboost` offer vastly better size/latency trade-offs than `random_forest`.

### 31. How is reproducibility enforced across runs?
Fixed random seeds (`configs/default.yaml`), saved split manifests (`split_FD001.json`), SHA-256 dataset & model checksums, `dvc.yaml` DAG, `requirements.txt`, and `scripts/run_all.ps1`.

### 32. What is the single biggest limitation of this project?
NASA C-MAPSS is simulated data without real-world sensor dropouts, maintenance resets, or unmodeled ambient shocks. MaintenX AI is explicitly a decision-support prototype, not a certified industrial control system.
