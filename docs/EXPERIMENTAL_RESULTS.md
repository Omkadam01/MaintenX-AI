# Experimental Results — NASA C-MAPSS FD001

Source artifact: `artifacts/evaluation/experiment_results_FD001.json`  
Hardware: Intel Core i5-8350U (8 logical CPUs), Python 3.13.0, Windows 11, CPU-only.

## Task A: RUL Regression Comparison (Ranked by Validation RMSE)

| Model | Val RMSE (all cyc) | Val MAE | Val R² | Test RMSE (cap 125) | Test MAE | Test NASA Score | Size (KB) | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`mlp_neural` (Val Champion)** | **15.85** | **10.83** | **0.856** | 15.85 | 11.47 | 662.9 | 244.4 | 22.24 |
| `lightgbm` | 16.19 | 11.43 | 0.850 | 15.34 | 11.21 | 428.9 | 629.4 | 3.60 |
| `xgboost` | 16.24 | 11.49 | 0.849 | **15.07** | **10.89** | **397.4** | 596.4 | 6.07 |
| `baseline_ridge` | 16.46 | 12.75 | 0.845 | 17.14 | 13.29 | 493.8 | 1.13 | 0.04 |
| `random_forest` | 16.87 | 12.57 | 0.837 | 16.72 | 12.16 | 554.7 | 15,209.6 | 12.14 |
| `baseline_median` | 45.06 | 36.04 | -0.165 | 49.20 | 38.01 | 166,491.3 | 0.41 | 0.00 |

### Scientific Integrity & Model Selection Analysis

- **`mlp_neural`** was selected strictly by **validation RMSE (15.85)** without ever touching the official test set.
- Multi-seed validation stability (`seeds=[42, 123, 2026]`): **16.272 ± 0.412** RMSE.
- Notably, on the official held-out test set, **`xgboost`** achieved lower RMSE (**15.07**) and dramatically better asymmetric NASA score (**397.4** vs **662.9**). Rather than retroactively swapping models using test data (data leakage!), we retain `fd001-mlp_neural-v1.0.0` as the active baseline and document `xgboost` as a top candidate for an asymmetric-loss validation objective.

### Champion RUL-Range Error Breakdown (Official Test, `mlp_neural`)

| True RUL Range | Count | MAE (cycles) | RMSE (cycles) | Bias (`pred - true`) |
|---|---:|---:|---:|---:|
| `0–30` (Critical) | 25 | **5.23** | **7.02** | +1.35 |
| `31–60` (Warning) | 14 | 7.60 | 8.93 | -0.57 |
| `61–90` (Monitor) | 15 | 18.77 | 22.76 | +11.97 |
| `91+` (Healthy) | 46 | 13.66 | 18.06 | -4.04 |

## Task B: Failure-Risk Classifier (`XGBClassifier`, ≤30 cycles horizon)

- Validation-selected threshold: **0.92**
- Validation F1: **0.868**
- Official Test F1: **0.818** | Test ROC-AUC: **0.990**

## Task C: Split-Conformal Prediction Intervals (90% Nominal)

- Calibrated half-width (from validation residuals): **±27.53 cycles**
- Empirical validation coverage: **90.0%**
- Empirical official test coverage: **92.0%**
