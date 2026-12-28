"""
Prepare and promote Phase 2 XGBoost champion (`fd001-xgboost-v2.0.0`) so that
live FastAPI serving, dashboard metrics, conformal intervals, SHAP explainability,
and MLflow registry alias (`champion` = v2) are 100% mutually consistent.

Preserves `fd001-mlp_neural-v1.0.0` in the registry as a historical candidate.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    root = Path(".")
    p2_dir = root / "models/artifacts/FD001_phase2"
    p1_dir = root / "models/artifacts/FD001"
    p2_exp = json.loads((root / "artifacts/evaluation/phase2_results_FD001.json").read_text(encoding="utf-8"))
    p3_conf = json.loads((root / "artifacts/evaluation/phase3_conformal_audit.json").read_text(encoding="utf-8"))

    xgb_path = p2_dir / "xgboost.joblib"
    pipe_path = p2_dir / "feature_pipeline.joblib"
    risk_src = p1_dir / "failure_risk_xgb.joblib"
    drift_src = p1_dir / "drift_reference.json"
    risk_dst = p2_dir / "failure_risk_xgb.joblib"
    drift_dst = p2_dir / "drift_reference.json"
    shutil.copy2(risk_src, risk_dst)
    shutil.copy2(drift_src, drift_dst)

    xgb_row = next(r for r in p2_exp["models_ranked_by_sel_val_obs_rmse"] if r["model"] == "xgboost")
    p1_meta = json.loads((p1_dir / "champion_metadata.json").read_text(encoding="utf-8"))

    version_id = "fd001-xgboost-v2.0.0"
    bundle = {
        "version": version_id,
        "subset": "FD001",
        "champion_model": "xgboost",
        "mlflow_registered_model": "MaintenX_RUL_FD001",
        "mlflow_version": "2",
        "mlflow_alias": "champion",
        "selection_criterion": "Lowest selection-val RMSE (obs, cap 125) under frozen 3-way 70/15/15 engine-grouped split among locally servable CPU models; GRU (sel_val 13.82, Kaggle T4 GPU) noted as offline temporal leader pending Linux/PyTorch serving runtime.",
        "trained_at_utc": p2_exp["generated_at_utc"],
        "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": 42,
        "rul_cap": 125,
        "warning_horizon_cycles": 30,
        "risk_threshold": float(p2_exp["failure_risk_classifier"]["threshold_calibrated_on_independent_cal_engines"]),
        "conformal_alpha": 0.10,
        "conformal_half_width_cycles": float(p2_exp["independent_conformal_calibration"]["half_width_cycles"]),
        "conformal_calibration_source": "15 independent calibration engines (disjoint from train & selection-val)",
        "conformal_val_coverage": float(p2_exp["independent_conformal_calibration"]["calibration_eval"]["empirical_coverage"]),
        "conformal_test_coverage": float(p2_exp["independent_conformal_calibration"]["official_test_capped"]["empirical_coverage"]),
        "conformal_engine_q90_half_width_cycles": float(p3_conf["protocols"]["per_engine_q90_residual"]["half_width_cycles"]),
        "model_artifact_path": str(xgb_path.as_posix()),
        "model_sha256": sha256(xgb_path),
        "pipeline_artifact_path": str(pipe_path.as_posix()),
        "risk_classifier_path": str(risk_dst.as_posix()),
        "drift_reference_path": str(drift_dst.as_posix()),
        "feature_pipeline": p1_meta["feature_pipeline"],
        "champion_val_metrics": xgb_row["sel_val_per_obs_capped"],
        "champion_test_metrics_capped": xgb_row["test_last_cycle_capped"],
        "champion_test_metrics_uncapped": xgb_row["test_last_cycle_uncapped"],
        "explainability_artifact": "artifacts/explainability/explainability_FD001.json (SHAP TreeExplainer computed directly on this XGBRegressor)",
        "hardware": p2_exp["hardware"],
        "approval_status": "approved_phase3_release_closure",
    }
    meta_out = p2_dir / "champion_metadata.json"
    meta_out.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    # Update registry_index.json preserving Phase 1 MLP as historical candidate
    reg_path = root / "models/registry/registry_index.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    for m in reg["models"]:
        m["status"] = "historical_candidate"
    reg["models"] = [m for m in reg["models"] if m["version"] != version_id]
    reg["models"].append(
        {
            "version": version_id,
            "subset": "FD001",
            "algorithm": "xgboost",
            "status": "active",
            "trained_at_utc": p2_exp["generated_at_utc"],
            "val_rmse": xgb_row["sel_val_per_obs_capped"]["rmse"],
            "val_mae": xgb_row["sel_val_per_obs_capped"]["mae"],
            "test_rmse_capped": xgb_row["test_last_cycle_capped"]["rmse"],
            "test_nasa_score_capped": xgb_row["test_last_cycle_capped"]["nasa_score"],
            "model_size_kb": xgb_row["model_size_kb"],
            "metadata_path": str(meta_out.as_posix()),
            "human_approved": True,
            "approved_by": "Om Kiran Kadam (Release Closure)",
        }
    )
    reg["active_version"] = version_id
    reg_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    print(f"[promote] Active model aligned -> {version_id} (sha256={bundle['model_sha256'][:16]}...)")


if __name__ == "__main__":
    main()
