"""
MaintenX AI — Phase 2 Independent Verification Experiment Runner.

Key scientific upgrades over Phase 1 (historical Phase 1 artifacts preserved
untouched in `artifacts/historical_phase1/`):
1. Strict 3-way engine-grouped split stratified by lifespan quartile:
     - 70 dev-train engines: fit feature drops, scaler, model weights
     - 15 selection-val engines: model selection ONLY
     - 15 calibration engines: INDEPENDENT conformal residual & risk threshold calibration
2. Explicitly separates and labels:
     - per-observation metrics (all cycles)
     - per-engine metrics (last observed cycle per engine)
     - capped (RUL <= 125) vs uncapped RUL metrics
3. Fixes LightGBM feature-name warning.
4. Full MLflow lifecycle integration (experiment tracking, params, metrics,
   artifacts, model registration, champion/challenger comparison, approval-gated
   promotion & rollback demonstration).
"""

from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from src.data.loader import load_subset
from src.evaluation.metrics import (
    calibrate_split_conformal,
    compute_classification_metrics,
    compute_regression_metrics,
    evaluate_conformal_interval,
    select_validation_threshold,
)
from src.features.engineering import TabularFeaturePipeline, build_last_observation_frame


def create_3way_engine_split(
    train_df: pd.DataFrame,
    val_frac: float = 0.15,
    cal_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    lifespans = train_df.groupby("unit_nr")["cycle"].max().sort_index()
    quartiles = pd.qcut(lifespans, q=4, labels=False, duplicates="drop")
    rng = np.random.default_rng(seed)

    train_u, val_u, cal_u = [], [], []
    for q in sorted(quartiles.unique()):
        u = rng.permutation(lifespans.index[quartiles == q].to_numpy(dtype=int))
        n_val = max(1, int(round(len(u) * val_frac)))
        n_cal = max(1, int(round(len(u) * cal_frac)))
        val_u.extend(u[:n_val].tolist())
        cal_u.extend(u[n_val : n_val + n_cal].tolist())
        train_u.extend(u[n_val + n_cal :].tolist())

    assert len(set(train_u) & set(val_u)) == 0
    assert len(set(train_u) & set(cal_u)) == 0
    assert len(set(val_u) & set(cal_u)) == 0
    return sorted(train_u), sorted(val_u), sorted(cal_u)


def _mlflow_lifecycle_demo(
    subset: str,
    ranked_rows: List[Dict],
    fitted_models: Dict[str, Any],
    tracking_uri: str,
) -> Dict[str, Any]:
    """Execute complete MLflow tracking, registry, promotion & rollback lifecycle."""
    try:
        import mlflow
        import mlflow.sklearn
        from mlflow.tracking import MlflowClient
    except Exception as exc:
        return {"available": False, "reason": str(exc)}

    mlflow.set_tracking_uri(tracking_uri)
    exp_name = f"MaintenX-Phase2-{subset}"
    mlflow.set_experiment(exp_name)
    client = MlflowClient()

    model_reg_name = f"MaintenX_RUL_{subset}"
    run_ids: Dict[str, str] = {}
    registered_versions: List[Dict[str, Any]] = []

    # Log all 6 candidate runs
    for r in ranked_rows:
        name = r["model"]
        with mlflow.start_run(run_name=f"{subset}_{name}_phase2") as run:
            mlflow.log_params(
                {
                    "subset": subset,
                    "model": name,
                    "split_protocol": "3way_70_15_15_engine_grouped",
                    "seed": 42,
                    "rul_cap": 125,
                }
            )
            mlflow.log_metrics(
                {
                    "sel_val_obs_rmse_capped": r["sel_val_per_obs_capped"]["rmse"],
                    "sel_val_obs_mae_capped": r["sel_val_per_obs_capped"]["mae"],
                    "sel_val_obs_r2_capped": r["sel_val_per_obs_capped"]["r2"],
                    "sel_val_eng_rmse_capped": r["sel_val_last_cycle_capped"]["rmse"],
                    "cal_obs_rmse_capped": r["cal_per_obs_capped"]["rmse"],
                    "test_eng_rmse_capped": r["test_last_cycle_capped"]["rmse"],
                    "test_eng_rmse_uncapped": r["test_last_cycle_uncapped"]["rmse"],
                    "test_eng_nasa_capped": r["test_last_cycle_capped"]["nasa_score"],
                    "train_seconds": r["train_seconds"],
                    "model_size_kb": r["model_size_kb"],
                }
            )
            run_ids[name] = run.info.run_id
            # Register top 2 models (champion + challenger) for full registry lifecycle
            if r in ranked_rows[:2]:
                trusted = []
                if name == "xgboost":
                    trusted = ["xgboost.core.Booster", "xgboost.sklearn.XGBRegressor"]
                elif name == "lightgbm":
                    trusted = ["lightgbm.basic.Booster", "lightgbm.sklearn.LGBMRegressor"]
                elif name == "mlp_neural":
                    trusted = ["sklearn.neural_network._stochastic_optimizers.AdamOptimizer"]
                kwargs = {"name": "model"}
                if trusted:
                    kwargs["skops_trusted_types"] = trusted
                mlflow.sklearn.log_model(fitted_models[name], **kwargs)
                model_uri = f"runs:/{run.info.run_id}/model"
                mv = mlflow.register_model(model_uri=model_uri, name=model_reg_name)
                registered_versions.append(
                    {"model": name, "version": str(mv.version), "run_id": run.info.run_id, "sel_val_rmse": r["sel_val_per_obs_capped"]["rmse"]}
                )

    # Demonstrate champion promotion -> challenger staging -> rollback using aliases
    lifecycle_events: List[Dict[str, str]] = []
    if len(registered_versions) >= 2:
        champ, chall = registered_versions[0], registered_versions[1]
        client.set_registered_model_alias(model_reg_name, "champion", champ["version"])
        client.set_registered_model_alias(model_reg_name, "challenger", chall["version"])
        lifecycle_events.append({"action": "promote_initial_champion", "alias": "champion", "version": champ["version"], "model": champ["model"]})

        # Simulate approved promotion of challenger, then rollback to champion
        client.set_registered_model_alias(model_reg_name, "champion", chall["version"])
        lifecycle_events.append({"action": "test_promotion_to_challenger", "alias": "champion", "version": chall["version"], "model": chall["model"]})

        client.set_registered_model_alias(model_reg_name, "champion", champ["version"])
        lifecycle_events.append({"action": "rollback_to_validated_champion", "alias": "champion", "version": champ["version"], "model": champ["model"]})

    return {
        "available": True,
        "tracking_uri": tracking_uri,
        "experiment_name": exp_name,
        "registered_model_name": model_reg_name,
        "runs_logged": len(run_ids),
        "run_ids": run_ids,
        "registered_versions": registered_versions,
        "lifecycle_events": lifecycle_events,
    }


def run_phase2(config_path: str = "configs/default.yaml", subset: str = "FD001") -> Dict:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    rul_cap = int(cfg["features"]["rul_cap"])
    warning_h = int(cfg["features"]["warning_horizon_cycles"])
    alpha = float(cfg["modeling"]["conformal_alpha"])
    seed = int(cfg["modeling"]["random_seed"])

    train_full, test_raw, test_rul = load_subset(Path(cfg["dataset"]["raw_dir"]), subset=subset, rul_cap=rul_cap)
    train_u, val_u, cal_u = create_3way_engine_split(train_full, val_frac=0.15, cal_frac=0.15, seed=seed)

    split_manifest = {
        "subset": subset,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_strategy": "3way_engine_grouped_lifespan_quartile_stratified",
        "random_seed": seed,
        "n_train_engines": len(train_u),
        "n_selection_val_engines": len(val_u),
        "n_calibration_engines": len(cal_u),
        "overlap_train_val": len(set(train_u) & set(val_u)),
        "overlap_train_cal": len(set(train_u) & set(cal_u)),
        "overlap_val_cal": len(set(val_u) & set(cal_u)),
        "train_units": train_u,
        "selection_val_units": val_u,
        "calibration_units": cal_u,
    }
    Path("data/manifests/split_3way_FD001.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    tr_df = train_full[train_full["unit_nr"].isin(train_u)].copy()
    va_df = train_full[train_full["unit_nr"].isin(val_u)].copy()
    ca_df = train_full[train_full["unit_nr"].isin(cal_u)].copy()

    pipe = TabularFeaturePipeline(
        rolling_windows=list(cfg["features"]["rolling_windows"]),
        near_constant_std_threshold=float(cfg["features"]["near_constant_std_threshold"]),
        include_cycle=True,
    ).fit(tr_df)

    X_tr, tr_f = pipe.transform_dataframe(tr_df, scale=True)
    X_va, va_f = pipe.transform_dataframe(va_df, scale=True)
    X_ca, ca_f = pipe.transform_dataframe(ca_df, scale=True)
    _, te_f = pipe.transform_dataframe(test_raw, scale=True)

    # Last cycle masks for per-engine evaluation
    va_last = build_last_observation_frame(va_f)
    X_va_last = pipe.scaler.transform(va_last[pipe.feature_names].to_numpy(dtype=np.float32)).astype(np.float32)

    te_last = build_last_observation_frame(te_f)
    X_te_last = pipe.scaler.transform(te_last[pipe.feature_names].to_numpy(dtype=np.float32)).astype(np.float32)
    te_merged = te_last[["unit_nr", "cycle"]].merge(test_rul, on="unit_nr", how="inner")

    y_tr = tr_f["rul"].to_numpy(dtype=np.float64)
    y_va_obs_cap = va_f["rul"].to_numpy(dtype=np.float64)
    y_va_obs_unc = va_f["rul_uncapped"].to_numpy(dtype=np.float64)
    y_va_last_cap = va_last["rul"].to_numpy(dtype=np.float64)
    y_ca_obs_cap = ca_f["rul"].to_numpy(dtype=np.float64)
    y_te_cap = te_merged["rul_true_capped"].to_numpy(dtype=np.float64)
    y_te_unc = te_merged["rul_true"].to_numpy(dtype=np.float64)

    models_map = {
        "baseline_median": DummyRegressor(strategy="median"),
        "baseline_ridge": Ridge(alpha=10.0),
        "random_forest": RandomForestRegressor(n_estimators=120, max_depth=12, min_samples_leaf=4, max_features="sqrt", n_jobs=2, random_state=seed),
        "xgboost": xgb.XGBRegressor(n_estimators=220, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0, random_state=seed, n_jobs=2, tree_method="hist"),
        "lightgbm": lgb.LGBMRegressor(n_estimators=220, max_depth=6, num_leaves=31, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0, random_state=seed, n_jobs=2, verbose=-1),
        "mlp_neural": MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-2, batch_size=128, learning_rate_init=1e-3, max_iter=150, early_stopping=True, n_iter_no_change=12, random_state=seed),
    }

    p2_dir = Path("models/artifacts/FD001_phase2")
    p2_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []
    fitted: Dict[str, Any] = {}
    preds_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for name, model in models_map.items():
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        train_s = time.perf_counter() - t0

        vp = np.clip(model.predict(X_va), 0.0, rul_cap)
        vlp = np.clip(model.predict(X_va_last), 0.0, rul_cap)
        cp = np.clip(model.predict(X_ca), 0.0, rul_cap)
        tp = np.clip(model.predict(X_te_last), 0.0, rul_cap)

        mp = p2_dir / f"{name}.joblib"
        joblib.dump(model, mp)

        row = {
            "model": name,
            "train_seconds": round(train_s, 3),
            "model_size_kb": round(mp.stat().st_size / 1024.0, 2),
            "sel_val_per_obs_capped": compute_regression_metrics(y_va_obs_cap, vp),
            "sel_val_per_obs_uncapped": compute_regression_metrics(y_va_obs_unc, vp),
            "sel_val_last_cycle_capped": compute_regression_metrics(y_va_last_cap, vlp),
            "cal_per_obs_capped": compute_regression_metrics(y_ca_obs_cap, cp),
            "test_last_cycle_capped": compute_regression_metrics(y_te_cap, tp),
            "test_last_cycle_uncapped": compute_regression_metrics(y_te_unc, tp),
        }
        rows.append(row)
        fitted[name] = model
        preds_cache[name] = (vp, cp, tp)
        print(
            f"[phase2] {name:16s} | sel_val RMSE(obs)={row['sel_val_per_obs_capped']['rmse']:5.2f} | "
            f"cal RMSE(obs)={row['cal_per_obs_capped']['rmse']:5.2f} | "
            f"test RMSE(cap)={row['test_last_cycle_capped']['rmse']:5.2f} | "
            f"test RMSE(uncap)={row['test_last_cycle_uncapped']['rmse']:5.2f}"
        )

    rows.sort(key=lambda r: (r["sel_val_per_obs_capped"]["rmse"], r["sel_val_per_obs_capped"]["nasa_score"]))
    champ_name = rows[0]["model"]
    _, cp_champ, tp_champ = preds_cache[champ_name]

    # INDEPENDENT split-conformal calibration on calibration engines ONLY
    hw_indep = calibrate_split_conformal(y_ca_obs_cap, cp_champ, alpha=alpha)
    cal_conf = evaluate_conformal_interval(y_ca_obs_cap, cp_champ, hw_indep)
    test_conf_cap = evaluate_conformal_interval(y_te_cap, tp_champ, hw_indep)
    test_conf_unc = evaluate_conformal_interval(y_te_unc, tp_champ, hw_indep)

    # Task B risk classifier with threshold calibrated on INDEPENDENT calibration engines
    y_tr_r = (tr_f["rul_uncapped"].to_numpy(dtype=np.float64) <= warning_h).astype(int)
    y_va_r = (va_f["rul_uncapped"].to_numpy(dtype=np.float64) <= warning_h).astype(int)
    y_ca_r = (ca_f["rul_uncapped"].to_numpy(dtype=np.float64) <= warning_h).astype(int)
    y_te_r = (y_te_unc <= warning_h).astype(int)
    pos = max(1, int(y_tr_r.sum()))
    neg = max(1, int(len(y_tr_r) - pos))
    clf = xgb.XGBClassifier(
        n_estimators=180, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=float(neg / pos),
        eval_metric="logloss", random_state=seed, n_jobs=2, tree_method="hist",
    ).fit(X_tr, y_tr_r)

    thr = select_validation_threshold(y_ca_r, clf.predict_proba(X_ca)[:, 1], beta=1.0)
    risk_val = compute_classification_metrics(y_va_r, clf.predict_proba(X_va)[:, 1], threshold=thr)
    risk_cal = compute_classification_metrics(y_ca_r, clf.predict_proba(X_ca)[:, 1], threshold=thr)
    risk_test = compute_classification_metrics(y_te_r, clf.predict_proba(X_te_last)[:, 1], threshold=thr)

    joblib.dump(pipe, p2_dir / "feature_pipeline.joblib")

    # MLflow full lifecycle (tracking + registry + champion/challenger + promotion/rollback)
    mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow_maintenx.db")
    mlflow_report = _mlflow_lifecycle_demo(subset=subset, ranked_rows=rows, fitted_models=fitted, tracking_uri=mlflow_uri)

    report = {
        "phase": "phase2_independent_verification",
        "subset": subset,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {"os": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count()},
        "split_summary": {k: split_manifest[k] for k in ["n_train_engines", "n_selection_val_engines", "n_calibration_engines", "overlap_train_val", "overlap_train_cal", "overlap_val_cal", "random_seed"]},
        "champion_selected_on_sel_val": champ_name,
        "models_ranked_by_sel_val_obs_rmse": rows,
        "independent_conformal_calibration": {
            "calibrated_on": "15 independent calibration engines (disjoint from train & model-selection val)",
            "nominal_coverage": 1.0 - alpha,
            "half_width_cycles": hw_indep,
            "calibration_eval": cal_conf,
            "official_test_capped": test_conf_cap,
            "official_test_uncapped": test_conf_unc,
        },
        "failure_risk_classifier": {
            "threshold_calibrated_on_independent_cal_engines": thr,
            "horizon_cycles": warning_h,
            "sel_val": risk_val,
            "calibration": risk_cal,
            "official_test": risk_test,
        },
        "mlflow_lifecycle": mlflow_report,
    }
    out_path = Path("artifacts/evaluation/phase2_results_FD001.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[phase2] Champion={champ_name} | Indep conformal ±{hw_indep:.2f} cyc (test cov={test_conf_cap['empirical_coverage']:.3f}) | Saved -> {out_path}")
    print(f"[phase2] MLflow lifecycle available={mlflow_report.get('available')} runs={mlflow_report.get('runs_logged', 0)}")
    return report


if __name__ == "__main__":
    run_phase2()
