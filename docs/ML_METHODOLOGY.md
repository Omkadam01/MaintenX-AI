# Machine Learning Methodology

## Problem Formulation

1. **Task A — Remaining Useful Life (RUL) Regression:** Piecewise-linear capped target `RUL = min(125, T_engine - cycle)` on run-to-failure training engines. Official test evaluated at the last observed cycle per engine.
2. **Task B — Early-Warning Failure-Risk Classification:** Separate `XGBClassifier` predicting `RUL_uncapped <= 30` cycles with `scale_pos_weight` class balancing and threshold selected on validation F1 (never test data).
3. **Task C — Uncertainty Quantification:** Split-conformal prediction intervals calibrated on validation absolute residuals (`alpha = 0.10`, 90% nominal marginal coverage).

## Causal Feature Engineering (153 Features)

Computed per `unit_nr` strictly backward in time using `TabularFeaturePipeline`:
- 2 active operational settings + 15 informative sensors (17 raw features)
- `cycle_elapsed` (observable operating age)
- Rolling means & stds over windows `[5, 10, 20]` (`min_periods=1`, std filled with 0 at cycle 1)
- First-difference `delta_1`, 5-cycle `delta_5`, and causal EWM (`span=10`)

All constant-column drops and `StandardScaler` statistics are fit exclusively on the 80 dev-train engines.

## NASA / PHM 2008 Asymmetric Scoring Function

$$S = \sum_{i=1}^{N} \begin{cases} e^{-d_i / 13} - 1, & d_i < 0 \\ e^{d_i / 10} - 1, & d_i \ge 0 \end{cases}, \quad d_i = \hat{y}_i - y_i$$

Late predictions ($d_i > 0$, over-estimating remaining life) are penalized more harshly than early predictions ($d_i < 0$). Lower score is better.
