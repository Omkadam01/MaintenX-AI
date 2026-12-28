# MLOps Workflow

## Lifecycle Stages (`dvc.yaml`)

1. **`acquire_data`** — verifies NASA C-MAPSS raw files & records SHA-256 provenance (`data/manifests/dataset_provenance.json`).
2. **`audit_and_split`** — generates EDA artifacts & engine-grouped split manifest (`data/manifests/split_FD001.json`).
3. **`train_and_evaluate`** — trains 6 RUL candidates, multi-seed stability, XGBoost failure-risk classifier, conformal calibration, explainability, and registers the validation-selected champion in `models/registry/registry_index.json`.
4. **`drift_verification`** — tests KS + PSI drift detection on unshifted validation sample vs. intentionally shifted (+2.5σ) scenario.
5. **`inference_benchmark`** — measures CPU warm-up latency, throughput, model size, and optional ONNX numerical equivalence.

## Experiment Tracking (MLflow)

`src/models/train.py` includes automatic MLflow logging (`_try_log_mlflow`) targeting `MLFLOW_TRACKING_URI` (default `file:./mlruns`). When `mlflow` is installed:
```bash
pip install mlflow
mlflow ui --backend-store-uri file:./mlruns
```

## Approval-Gated Promotion & Rollback

No candidate model is promoted autonomously. Promotion requires an explicit API call recording `approved_by` and `reason` in the `audit_events` table:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/models/promote \
  -H "Content-Type: application/json" \
  -d '{"version":"fd001-mlp_neural-v1.0.0","approved_by":"Om Kiran Kadam","reason":"Verified validation RMSE acceptance criteria."}'
```
