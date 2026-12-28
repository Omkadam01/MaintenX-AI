# Model Card — `fd001-mlp_neural-v1.0.0`

- **Model Type:** scikit-learn `MLPRegressor((64, 32), relu, alpha=0.01, early_stopping=True)`
- **Companion Risk Model:** `XGBClassifier` (`failure_risk_xgb.joblib`, horizon ≤ 30 cycles)
- **Dataset:** NASA C-MAPSS `FD001` (80 dev-train / 20 val / 100 official test engines)
- **Inputs:** 153 strictly causal engineered features derived from 2 op settings + 15 informative sensors + cycle elapsed.
- **Outputs:** Predicted RUL (clipped `[0, 125]` cycles), 90% nominal split-conformal bounds (`±27.53` cycles), and optional failure-risk score.
- **Intended Use:** Academic/portfolio predictive maintenance decision-support dashboard and MLOps demonstration.
- **Out-of-Scope / Prohibited Use:** Safety-critical control, automated machinery shutdown, real-world aviation maintenance without independent field validation and certification.
- **Key Metrics:** Val RMSE `15.85` (multi-seed `16.27 ± 0.41`), Official Test RMSE `15.85`, Critical-range MAE `5.23` cycles, Conformal test coverage `92.0%`.
- **Artifact Size:** `244.44 KB` (`models/artifacts/FD001/mlp_neural.joblib`).
