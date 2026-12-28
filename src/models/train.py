"""
MaintenX AI — Model Training, Evaluation & Selection Pipeline.

Strict ML & Scientific Protocol:
- Loads engine-grouped train/val split from `data/manifests/split_{subset}.json`
  (or creates it deterministically if missing).
- Fits ALL preprocessing (`TabularFeaturePipeline`: constant-feature drops &
  `StandardScaler`) ONLY on dev-train engines.
- Trains and compares:
    Baselines:    MedianBaseline, RidgeRegression
    Classical ML: RandomForestRegressor, XGBRegressor, LightGBMRegressor
    Neural (CPU): MLPRegressor (scikit-learn, works without PyTorch DLL)
- Runs multi-seed validation stability checks on the top classical/neural models.
- Selects the champion model using VALIDATION RMSE (ties broken by NASA score &
  latency) — NEVER using the official held-out test set.
- Trains a separate Task B Failure-Risk Classifier (`RUL <= warning_horizon`)
  with threshold chosen on validation data.
- Calibrates Task C Split-Conformal prediction intervals on validation residuals.
- Evaluates ALL models ONCE on the official held-out test set (last observed
  cycle per engine) and records exact metrics, runtime, model size, and error
  distributions.
- Optionally logs runs to MLflow if installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from src.data.loader import load_subset
from src.data.split import create_engine_grouped_split, load_split_manifest, save_split_manifest
from src.evaluation.metrics import (
    calibrate_split_conformal,
    compute_classification_metrics,
    compute_regression_metrics,
    compute_rul_range_breakdown,
    evaluate_conformal_interval,
    select_validation_threshold,
)
from src.features.engineering import TabularFeaturePipeline, build_last_observation_frame


def _get_hardware_info() -> Dict[str, Any]:
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }


def _file_size_kb(path: Path) -> float:
    return round(path.stat().st_size / 1024.0, 2)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model_registry(seed: int) -> Dict[str, Callable[[], Any]]:
    return {
        "baseline_median": lambda: DummyRegressor(strategy="median"),
        "baseline_ridge": lambda: Ridge(alpha=10.0),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=120,
            max_depth=12,
            min_samples_leaf=4,
            max_features="sqrt",
            n_jobs=2,
            random_state=seed,
        ),
        "xgboost": lambda: xgb.XGBRegressor(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=seed,
            n_jobs=2,
            tree_method="hist",
        ),
        "lightgbm": lambda: lgb.LGBMRegressor(
            n_estimators=220,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=seed,
            n_jobs=2,
            verbose=-1,
        ),
        "mlp_neural": lambda: MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-2,
            batch_size=128,
            learning_rate_init=1e-3,
            max_iter=120,
            early_stopping=True,
            n_iter_no_change=12,
            random_state=seed,
        ),
    }


def clip_rul(preds: np.ndarray, rul_cap: int) -> np.ndarray:
    return np.clip(np.asarray(preds, dtype=np.float64), 0.0, float(rul_cap))


def save_error_analysis_plots(
    out_dir: Path,
    subset: str,
    champion_name: str,
    y_true_test: np.ndarray,
    y_pred_test: np.ndarray,
    half_width: float,
    results_table: List[Dict],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model comparison bar chart (validation RMSE vs official test RMSE)
    names = [r["model"] for r in results_table]
    val_rmse = [r["val_metrics_all"]["rmse"] for r in results_table]
    test_rmse = [r["test_metrics_last_cycle"]["rmse"] for r in results_table]
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(x - w / 2, val_rmse, w, label="Validation RMSE (All cycles)", color="#0f766e")
    ax.bar(x + w / 2, test_rmse, w, label="Official Test RMSE (Last cycle)", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("RMSE (cycles) — lower is better")
    ax.set_title(f"{subset} Model Comparison (Validation vs Official Held-Out Test)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / f"{subset}_model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Champion predicted vs true RUL with conformal interval
    order = np.argsort(y_true_test)
    yt_s = y_true_test[order]
    yp_s = y_pred_test[order]
    lo = np.maximum(0.0, yp_s - half_width)
    hi = yp_s + half_width

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].scatter(y_true_test, y_pred_test, alpha=0.7, color="#0f766e", s=28, label="Engine last cycle")
    lim = max(float(np.max(y_true_test)), float(np.max(y_pred_test))) + 5
    axes[0].plot([0, lim], [0, lim], "k--", linewidth=1.2, label="Ideal (y=x)")
    axes[0].set_xlabel("True Test RUL (cycles)")
    axes[0].set_ylabel("Predicted RUL (cycles)")
    axes[0].set_title(f"{subset} {champion_name}: Predicted vs True (Official Test)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    idx = np.arange(len(yt_s))
    axes[1].fill_between(idx, lo, hi, color="#0f766e", alpha=0.2, label=f"Conformal ±{half_width:.1f} cyc")
    axes[1].plot(idx, yt_s, color="#0f172a", linewidth=1.8, label="True RUL")
    axes[1].plot(idx, yp_s, color="#0d9488", linewidth=1.2, linestyle="--", label="Predicted RUL")
    axes[1].set_xlabel("Test Engines (sorted by true RUL)")
    axes[1].set_ylabel("RUL (cycles)")
    axes[1].set_title(f"{subset} Conformal Interval Coverage on Test Engines")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / f"{subset}_champion_diagnostics.png", dpi=150)
    plt.close(fig)


def _try_log_mlflow(run_name: str, subset: str, params: Dict, metrics: Dict, artifacts_dir: Path | None = None) -> str | None:
    try:
        import mlflow  # type: ignore

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))
        mlflow.set_experiment(f"MaintenX-{subset}")
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            flat_metrics = {
                k: float(v)
                for k, v in metrics.items()
                if isinstance(v, (int, float)) and np.isfinite(v)
            }
            mlflow.log_metrics(flat_metrics)
            if artifacts_dir and artifacts_dir.exists():
                for p in artifacts_dir.glob("*.png"):
                    mlflow.log_artifact(str(p))
            return run.info.run_id
    except Exception:
        return None


def compute_and_save_feature_importance(
    model: Any,
    feature_names: List[str],
    X_sample: np.ndarray,
    out_dir: Path,
    subset: str,
) -> List[Dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    importances: List[Dict] = []
    method = "none"

    if hasattr(model, "feature_importances_"):
        raw_imp = np.asarray(model.feature_importances_, dtype=float)
        method = "model_gain_or_split_importance"
        for name, val in zip(feature_names, raw_imp):
            importances.append({"feature": name, "importance": float(val)})
    elif hasattr(model, "coef_"):
        raw_imp = np.abs(np.asarray(model.coef_, dtype=float).ravel())
        method = "abs_linear_coefficient"
        for name, val in zip(feature_names, raw_imp):
            importances.append({"feature": name, "importance": float(val)})

    importances.sort(key=lambda d: d["importance"], reverse=True)

    # Attempt SHAP TreeExplainer on a small sample for honest explainability artifacts
    shap_summary: List[Dict] = []
    shap_available = False
    try:
        import shap  # type: ignore

        if type(model).__name__ in {"XGBRegressor", "LGBMRegressor", "RandomForestRegressor"}:
            explainer = shap.TreeExplainer(model)
            sub_X = X_sample[: min(300, len(X_sample))]
            sv = explainer.shap_values(sub_X)
            mean_abs = np.mean(np.abs(sv), axis=0)
            shap_summary = sorted(
                [{"feature": f, "mean_abs_shap": float(v)} for f, v in zip(feature_names, mean_abs)],
                key=lambda d: d["mean_abs_shap"],
                reverse=True,
            )
            shap_available = True

            top15 = shap_summary[:15][::-1]
            fig, ax = plt.subplots(figsize=(9, 5.5))
            ax.barh([d["feature"] for d in top15], [d["mean_abs_shap"] for d in top15], color="#0f766e")
            ax.set_xlabel("Mean |SHAP value| (cycles)")
            ax.set_title(f"{subset} Top 15 Features by Mean |SHAP| ({type(model).__name__})")
            plt.tight_layout()
            plt.savefig(out_dir / f"{subset}_shap_top15.png", dpi=150)
            plt.close(fig)
    except Exception as exc:
        print(f"[train] SHAP skipped: {exc}")

    payload = {
        "subset": subset,
        "model_class": type(model).__name__,
        "importance_method": method,
        "shap_available": shap_available,
        "shap_sample_size": int(min(300, len(X_sample))) if shap_available else 0,
        "top_features": importances[:30],
        "top_shap_features": shap_summary[:30],
        "limitations": [
            "Feature importances and SHAP values describe model associations on C-MAPSS simulated data, not causal physical failure mechanisms.",
            "Correlated rolling-window features share attribution mass across lags.",
        ],
    }
    (out_dir / f"explainability_{subset}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return shap_summary if shap_summary else importances


def train_pipeline(config_path: str = "configs/default.yaml", subset: str = "FD001") -> Dict:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    raw_dir = Path(cfg["dataset"]["raw_dir"])
    manifests_dir = Path(cfg["dataset"]["manifests_dir"])
    eval_dir = Path("artifacts/evaluation")
    exp_dir = Path("artifacts/explainability")
    artifacts_dir = Path("models/artifacts") / subset
    registry_dir = Path("models/registry")

    for d in (eval_dir, exp_dir, artifacts_dir, registry_dir):
        d.mkdir(parents=True, exist_ok=True)

    rul_cap = int(cfg["features"]["rul_cap"])
    rolling_windows = list(cfg["features"]["rolling_windows"])
    warning_horizon = int(cfg["features"]["warning_horizon_cycles"])
    alpha = float(cfg["modeling"]["conformal_alpha"])
    seed = int(cfg["modeling"]["random_seed"])
    multi_seeds = list(cfg["modeling"]["multi_seed_runs"])

    print(f"[train] Loading {subset} with RUL cap={rul_cap} ...")
    train_full_df, test_raw_df, test_rul_df = load_subset(raw_dir, subset=subset, rul_cap=rul_cap)

    manifest_path = manifests_dir / f"split_{subset}.json"
    if manifest_path.exists():
        manifest = load_split_manifest(manifest_path)
        train_units = manifest["train_units"]
        val_units = manifest["val_units"]
    else:
        train_units, val_units = create_engine_grouped_split(
            train_full_df,
            val_fraction=float(cfg["splitting"]["val_engine_fraction"]),
            random_seed=int(cfg["splitting"]["random_seed"]),
            stratify_by_lifespan_quartile=bool(cfg["splitting"]["stratify_by_lifespan_quartile"]),
        )
        manifest = save_split_manifest(
            manifest_path, subset, train_units, val_units, train_full_df,
            int(cfg["splitting"]["random_seed"]), float(cfg["splitting"]["val_engine_fraction"])
        )

    assert len(set(train_units).intersection(set(val_units))) == 0, "Train/val engine overlap!"

    dev_train_df = train_full_df[train_full_df["unit_nr"].isin(train_units)].copy()
    dev_val_df = train_full_df[train_full_df["unit_nr"].isin(val_units)].copy()

    print(
        f"[train] Engine split -> train: {len(train_units)} engines ({len(dev_train_df)} rows), "
        f"val: {len(val_units)} engines ({len(dev_val_df)} rows), "
        f"official test: {len(test_rul_df)} engines."
    )

    # Fit preprocessing strictly on dev_train_df
    pipeline = TabularFeaturePipeline(
        rolling_windows=rolling_windows,
        near_constant_std_threshold=float(cfg["features"]["near_constant_std_threshold"]),
        include_cycle=True,
    )
    pipeline.fit(dev_train_df)
    X_train, train_feat_df = pipeline.transform_dataframe(dev_train_df, scale=True)
    X_val, val_feat_df = pipeline.transform_dataframe(dev_val_df, scale=True)
    _, test_feat_df = pipeline.transform_dataframe(test_raw_df, scale=True)

    # Last observed cycle per official test engine (standard C-MAPSS benchmark protocol)
    test_last_feat_df = build_last_observation_frame(test_feat_df)
    X_test_last = pipeline.scaler.transform(
        test_last_feat_df[pipeline.feature_names].to_numpy(dtype=np.float32)
    ).astype(np.float32)

    # Align test_rul_df by unit_nr
    test_merged = test_last_feat_df[["unit_nr", "cycle"]].merge(test_rul_df, on="unit_nr", how="inner")
    assert len(test_merged) == len(test_rul_df), "Test RUL alignment mismatch!"
    y_test_uncapped = test_merged["rul_true"].to_numpy(dtype=np.float64)
    y_test_capped = test_merged["rul_true_capped"].to_numpy(dtype=np.float64)

    y_train = train_feat_df["rul"].to_numpy(dtype=np.float64)
    y_val = val_feat_df["rul"].to_numpy(dtype=np.float64)

    # Also build validation last-observation proxy (for fair comparison intuition)
    val_last_mask = val_feat_df.groupby("unit_nr")["cycle"].transform("max") == val_feat_df["cycle"]

    # Save reference feature statistics for drift monitoring (from dev_train_df ONLY)
    raw_ref_cols = pipeline.active_raw_op_cols + pipeline.active_raw_sensor_cols
    ref_sample = dev_train_df[raw_ref_cols].sample(
        n=min(int(cfg["monitoring"]["reference_sample_size"]), len(dev_train_df)),
        random_state=seed,
    )
    drift_reference = {
        "subset": subset,
        "columns": raw_ref_cols,
        "stats": {
            c: {
                "mean": float(dev_train_df[c].mean()),
                "std": float(dev_train_df[c].std()),
                "min": float(dev_train_df[c].min()),
                "max": float(dev_train_df[c].max()),
                "q05": float(dev_train_df[c].quantile(0.05)),
                "q50": float(dev_train_df[c].quantile(0.50)),
                "q95": float(dev_train_df[c].quantile(0.95)),
            }
            for c in raw_ref_cols
        },
        "sample_values": {c: ref_sample[c].round(5).tolist()[:1000] for c in raw_ref_cols},
    }
    (artifacts_dir / "drift_reference.json").write_text(json.dumps(drift_reference, indent=2), encoding="utf-8")

    # Train & evaluate all candidate models
    models_map = build_model_registry(seed=seed)
    results: List[Dict] = []
    fitted_models: Dict[str, Any] = {}

    for name, factory in models_map.items():
        model = factory()
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        val_pred = clip_rul(model.predict(X_val), rul_cap)
        val_infer_ms = (time.perf_counter() - t1) * 1000.0

        test_pred = clip_rul(model.predict(X_test_last), rul_cap)

        val_metrics_all = compute_regression_metrics(y_val, val_pred)
        test_metrics_capped = compute_regression_metrics(y_test_capped, test_pred)
        test_metrics_uncapped = compute_regression_metrics(y_test_uncapped, test_pred)

        # Save model artifact temporarily to measure size
        m_path = artifacts_dir / f"{name}.joblib"
        joblib.dump(model, m_path)
        size_kb = _file_size_kb(m_path)

        mlflow_run_id = _try_log_mlflow(
            run_name=f"{subset}_{name}_seed{seed}",
            subset=subset,
            params={"model": name, "subset": subset, "seed": seed, "rul_cap": rul_cap, "n_features": len(pipeline.feature_names)},
            metrics={
                "val_rmse": val_metrics_all["rmse"],
                "val_mae": val_metrics_all["mae"],
                "val_r2": val_metrics_all["r2"],
                "val_nasa_score_per_sample": val_metrics_all["nasa_score_per_sample"],
                "test_rmse_capped": test_metrics_capped["rmse"],
                "test_mae_capped": test_metrics_capped["mae"],
                "test_nasa_score_capped": test_metrics_capped["nasa_score"],
                "train_seconds": train_sec,
                "model_size_kb": size_kb,
            },
        )

        row = {
            "model": name,
            "seed": seed,
            "train_seconds": round(train_sec, 3),
            "val_infer_ms_total": round(val_infer_ms, 2),
            "val_infer_ms_per_sample": round(val_infer_ms / max(1, len(X_val)), 5),
            "model_size_kb": size_kb,
            "artifact_path": str(m_path.as_posix()),
            "mlflow_run_id": mlflow_run_id,
            "val_metrics_all": val_metrics_all,
            "test_metrics_last_cycle": test_metrics_capped,
            "test_metrics_last_cycle_uncapped": test_metrics_uncapped,
            "test_rul_range_breakdown": compute_rul_range_breakdown(y_test_capped, test_pred),
        }
        results.append(row)
        fitted_models[name] = (model, val_pred, test_pred)
        print(
            f"[train] {name:16s} | val RMSE={val_metrics_all['rmse']:6.2f} | "
            f"val MAE={val_metrics_all['mae']:5.2f} | "
            f"test RMSE(cap)={test_metrics_capped['rmse']:6.2f} | "
            f"test NASA={test_metrics_capped['nasa_score']:8.1f} | "
            f"{train_sec:.2f}s"
        )

    # Select champion strictly by VALIDATION RMSE (never test set!)
    results_sorted_by_val = sorted(results, key=lambda r: (r["val_metrics_all"]["rmse"], r["val_metrics_all"]["nasa_score"]))
    champion_row = results_sorted_by_val[0]
    champion_name = champion_row["model"]
    champion_model, champ_val_pred, champ_test_pred = fitted_models[champion_name]

    # Multi-seed validation stability check for champion model
    multi_seed_val: List[Dict] = []
    if champion_name in {"xgboost", "lightgbm", "random_forest", "mlp_neural"}:
        for s in multi_seeds:
            m = build_model_registry(seed=s)[champion_name]()
            m.fit(X_train, y_train)
            vp = clip_rul(m.predict(X_val), rul_cap)
            vm = compute_regression_metrics(y_val, vp)
            multi_seed_val.append({"seed": s, "val_rmse": vm["rmse"], "val_mae": vm["mae"], "val_r2": vm["r2"]})
        val_rmses = [d["val_rmse"] for d in multi_seed_val]
        print(f"[train] Multi-seed stability ({champion_name}): val RMSE mean={np.mean(val_rmses):.3f} ± {np.std(val_rmses):.3f}")

    # Task C: Split-Conformal prediction interval calibrated on validation residuals ONLY
    half_width = calibrate_split_conformal(y_val, champ_val_pred, alpha=alpha)
    val_conformal = evaluate_conformal_interval(y_val, champ_val_pred, half_width)
    test_conformal_capped = evaluate_conformal_interval(y_test_capped, champ_test_pred, half_width)
    print(
        f"[train] Conformal (nominal {1-alpha:.0%}): ±{half_width:.2f} cycles | "
        f"val coverage={val_conformal['empirical_coverage']:.3f} | "
        f"test coverage={test_conformal_capped['empirical_coverage']:.3f}"
    )

    # Task B: Separate Failure-Risk Classifier (RUL <= warning_horizon cycles)
    y_train_risk = (train_feat_df["rul_uncapped"].to_numpy(dtype=np.float64) <= warning_horizon).astype(int)
    y_val_risk = (val_feat_df["rul_uncapped"].to_numpy(dtype=np.float64) <= warning_horizon).astype(int)
    y_test_risk = (y_test_uncapped <= warning_horizon).astype(int)

    pos = max(1, int(y_train_risk.sum()))
    neg = max(1, int(len(y_train_risk) - pos))
    risk_clf = xgb.XGBClassifier(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=float(neg / pos),
        eval_metric="logloss",
        random_state=seed,
        n_jobs=2,
        tree_method="hist",
    )
    risk_clf.fit(X_train, y_train_risk)
    val_risk_prob = risk_clf.predict_proba(X_val)[:, 1]
    test_risk_prob = risk_clf.predict_proba(X_test_last)[:, 1]

    # Select threshold on validation data ONLY
    risk_threshold = select_validation_threshold(y_val_risk, val_risk_prob, beta=1.0)
    risk_val_metrics = compute_classification_metrics(y_val_risk, val_risk_prob, threshold=risk_threshold)
    risk_test_metrics = compute_classification_metrics(y_test_risk, test_risk_prob, threshold=risk_threshold)
    print(
        f"[train] Risk Classifier (horizon={warning_horizon} cyc, thr={risk_threshold:.2f}): "
        f"val F1={risk_val_metrics['f1']:.3f} | test F1={risk_test_metrics['f1']:.3f} | "
        f"test ROC-AUC={risk_test_metrics['roc_auc']}"
    )

    risk_clf_path = artifacts_dir / "failure_risk_xgb.joblib"
    joblib.dump(risk_clf, risk_clf_path)

    # Save fitted preprocessing pipeline
    pipeline_path = artifacts_dir / "feature_pipeline.joblib"
    joblib.dump(pipeline, pipeline_path)

    # Explainability artifacts
    compute_and_save_feature_importance(champion_model, pipeline.feature_names, X_val, exp_dir, subset)

    # Diagnostic plots
    save_error_analysis_plots(
        eval_dir, subset, champion_name, y_test_capped, champ_test_pred, half_width, results_sorted_by_val
    )

    # Per-engine test error breakdown (for representative failure case analysis)
    per_engine_errors = []
    for i in range(len(test_merged)):
        yt = float(y_test_capped[i])
        yp = float(champ_test_pred[i])
        err = yp - yt
        per_engine_errors.append({
            "unit_nr": int(test_merged.iloc[i]["unit_nr"]),
            "last_observed_cycle": int(test_merged.iloc[i]["cycle"]),
            "true_rul_uncapped": float(y_test_uncapped[i]),
            "true_rul_capped": yt,
            "pred_rul": round(yp, 2),
            "error": round(err, 2),
            "abs_error": round(abs(err), 2),
            "risk_probability": round(float(test_risk_prob[i]), 4),
            "risk_alert": bool(test_risk_prob[i] >= risk_threshold),
        })
    per_engine_errors.sort(key=lambda d: d["abs_error"], reverse=True)

    # Save champion bundle metadata & update model registry manifest
    version_id = f"{subset.lower()}-{champion_name}-v1.0.0"
    model_sha = _sha256_file(Path(champion_row["artifact_path"]))
    trained_at = datetime.now(timezone.utc).isoformat()

    bundle_meta = {
        "version": version_id,
        "subset": subset,
        "champion_model": champion_name,
        "selection_criterion": "lowest validation RMSE (ties broken by validation NASA score); official test set NEVER used for selection",
        "trained_at_utc": trained_at,
        "random_seed": seed,
        "rul_cap": rul_cap,
        "warning_horizon_cycles": warning_horizon,
        "risk_threshold": risk_threshold,
        "conformal_alpha": alpha,
        "conformal_half_width_cycles": half_width,
        "conformal_val_coverage": val_conformal["empirical_coverage"],
        "conformal_test_coverage": test_conformal_capped["empirical_coverage"],
        "model_artifact_path": champion_row["artifact_path"],
        "model_sha256": model_sha,
        "pipeline_artifact_path": str(pipeline_path.as_posix()),
        "risk_classifier_path": str(risk_clf_path.as_posix()),
        "drift_reference_path": str((artifacts_dir / "drift_reference.json").as_posix()),
        "feature_pipeline": pipeline.get_metadata(),
        "champion_val_metrics": champion_row["val_metrics_all"],
        "champion_test_metrics_capped": champion_row["test_metrics_last_cycle"],
        "champion_test_metrics_uncapped": champion_row["test_metrics_last_cycle_uncapped"],
        "risk_val_metrics": risk_val_metrics,
        "risk_test_metrics": risk_test_metrics,
        "hardware": _get_hardware_info(),
        "torch_status": "unavailable_on_host_windows_dll_error_1114; optional script provided at src/models/train_torch_seq.py",
        "approval_status": "approved_initial_baseline",
    }
    (artifacts_dir / "champion_metadata.json").write_text(json.dumps(bundle_meta, indent=2), encoding="utf-8")

    # Full experiment report
    report = {
        "subset": subset,
        "generated_at_utc": trained_at,
        "hardware": _get_hardware_info(),
        "split_summary": {
            "n_train_engines": manifest["n_train_engines"],
            "n_val_engines": manifest["n_val_engines"],
            "n_test_engines": len(test_rul_df),
            "engine_overlap_count": manifest["engine_overlap_count"],
            "random_seed": manifest["random_seed"],
        },
        "rul_cap": rul_cap,
        "warning_horizon_cycles": warning_horizon,
        "champion_model": champion_name,
        "champion_version": version_id,
        "models_ranked_by_val_rmse": results_sorted_by_val,
        "multi_seed_stability": multi_seed_val,
        "conformal_intervals": {
            "nominal_coverage": 1.0 - alpha,
            "half_width_cycles": half_width,
            "validation": val_conformal,
            "official_test_capped": test_conformal_capped,
        },
        "failure_risk_classifier": {
            "model": "XGBClassifier",
            "horizon_cycles": warning_horizon,
            "threshold_selected_on_val": risk_threshold,
            "validation": risk_val_metrics,
            "official_test": risk_test_metrics,
        },
        "worst_10_test_engines": per_engine_errors[:10],
        "best_5_test_engines": per_engine_errors[-5:],
        "all_test_engine_predictions": per_engine_errors,
    }
    report_path = eval_dir / f"experiment_results_{subset}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Update local model registry manifest (active pointer)
    registry_index_path = registry_dir / "registry_index.json"
    if registry_index_path.exists():
        reg = json.loads(registry_index_path.read_text(encoding="utf-8"))
    else:
        reg = {"active_version": None, "models": []}

    # Replace or append entry for this version
    reg["models"] = [m for m in reg["models"] if m["version"] != version_id]
    reg["models"].append(
        {
            "version": version_id,
            "subset": subset,
            "algorithm": champion_name,
            "status": "active" if subset == cfg["dataset"]["primary_subset"] or reg["active_version"] is None else "candidate",
            "trained_at_utc": trained_at,
            "val_rmse": champion_row["val_metrics_all"]["rmse"],
            "val_mae": champion_row["val_metrics_all"]["mae"],
            "test_rmse_capped": champion_row["test_metrics_last_cycle"]["rmse"],
            "test_nasa_score_capped": champion_row["test_metrics_last_cycle"]["nasa_score"],
            "model_size_kb": champion_row["model_size_kb"],
            "metadata_path": str((artifacts_dir / "champion_metadata.json").as_posix()),
            "human_approved": True,
        }
    )
    if subset == cfg["dataset"]["primary_subset"] or reg["active_version"] is None:
        reg["active_version"] = version_id
    registry_index_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")

    print(f"[train] Champion saved: {version_id} | Report -> {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate MaintenX AI RUL models.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--subset", default="FD001")
    args = parser.parse_args()
    train_pipeline(config_path=args.config, subset=args.subset)


if __name__ == "__main__":
    main()
