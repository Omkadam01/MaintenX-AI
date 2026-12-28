# Automated Test Results

**Command executed:** `python -m pytest tests/ -v`  
**Result:** **14 passed, 5 warnings, 0 failed in 10.34s**  
**Environment:** Windows 11 Pro, Python 3.13.0, pytest 9.2.0

## Unit Tests (`tests/unit/test_data_and_leakage.py`)

| Test | Status | Verifies |
|---|---|---|
| `test_engine_grouped_split_has_zero_overlap` | PASSED | No engine appears in both train and val |
| `test_rul_target_derivation_and_cap` | PASSED | Run-to-failure RUL calculation & cap at 125 |
| `test_causal_features_never_depend_on_future_cycles` | PASSED | Mutating future cycles leaves past features bit-identical |
| `test_pipeline_drops_constants_and_forbids_targets` | PASSED | Constant sensors dropped; forbidden target cols blocked |
| `test_sequence_windows_do_not_cross_engine_boundaries` | PASSED | Causal windowing never bleeds across engine IDs |
| `test_nasa_phm_score_asymmetry` | PASSED | Late over-prediction penalized harsher than early |
| `test_conformal_interval_coverage` | PASSED | Split-conformal empirical coverage sanity check |
| `test_drift_detector_distinguishes_stable_and_shifted` | PASSED | PSI/KS flags +3σ shift, passes unshifted Gaussian |
| `test_real_fd001_schema_and_alignment` | PASSED | Real FD001 100 train/100 test/100 RUL alignment, 0 NaNs |

## Integration Tests (`tests/integration/test_api.py`)

| Test | Status | Verifies |
|---|---|---|
| `test_health_and_metrics` | PASSED | `/health` 200 OK & Prometheus `/metrics` exposition |
| `test_ready_and_models_active` | PASSED | `/ready` & `/api/v1/models/active` serve trained model |
| `test_predict_rul_valid_and_invalid` | PASSED | Real prediction bounds + HTTP 422 on invalid sensor |
| `test_batch_predict_and_maintenance_workflow` | PASSED | Batch inference & maintenance DB persistence |
| `test_assets_replay_and_monitoring` | PASSED | Fleet list, monitoring JSON, replay without RUL leak |

## Not Executed on Host

- Frontend `tsc && vite build` and Playwright UI E2E tests (Node.js/npm not installed on host).
- Docker image builds (Docker not installed on host).
