# Dataset Audit — NASA C-MAPSS FD001

Source report: `artifacts/eda/audit_FD001.json`  
Provenance manifest: `data/manifests/dataset_provenance.json`

## Summary Statistics (FD001)

| Metric | Value |
|---|---:|
| Training rows (run-to-failure) | 20,631 |
| Training engines | 100 |
| Test rows (truncated trajectories) | 13,096 |
| Test engines | 100 |
| Missing values (train / test) | 0 / 0 |
| Duplicate `(unit_nr, cycle)` rows | 0 / 0 |
| Train lifespan (min / mean / median / max) | 128 / 206.31 / 199.0 / 362 cycles |
| Test observed length (min / mean / median / max) | 31 / 130.96 / 133.5 / 303 cycles |
| Official test true RUL (min / mean / median / max) | 7.0 / 75.52 / 86.0 / 145.0 cycles |

## Engine-Grouped Development Split (`split_FD001.json`, seed=42)

- **Strategy:** Stratified by engine lifespan quartile, grouped strictly by `unit_nr`.
- **Dev Train:** 80 engines (16,590 rows, mean lifespan **207.38** cycles).
- **Validation:** 20 engines (4,041 rows, mean lifespan **202.05** cycles).
- **Engine Overlap:** **0** (verified programmatically and via pytest).

## Feature Variance Audit (Dev-Train Split Only)

- **Constant columns dropped (7):** `op_setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`.
- **Informative columns kept (17):** `op_setting_1`, `op_setting_2`, `sensor_2`, `sensor_3`, `sensor_4`, `sensor_6`, `sensor_7`, `sensor_8`, `sensor_9`, `sensor_11`, `sensor_12`, `sensor_13`, `sensor_14`, `sensor_15`, `sensor_17`, `sensor_20`, `sensor_21`.

Generated diagnostic plots in `artifacts/eda/`:
- `FD001_distributions.png`
- `FD001_sensor_correlation.png`
- `FD001_degradation_trajectories.png`
