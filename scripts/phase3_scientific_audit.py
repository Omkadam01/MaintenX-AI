"""
MaintenX AI — Phase 3 Scientific Audit: Engine-Aware Conformal Calibration.

Investigates within-engine dependence in Phase 2 observation-level calibration
(3,175 correlated rows from 15 engines) by comparing three calibration protocols
on the exact same Phase 2 `xgboost` champion and 3-way split (`split_3way_FD001.json`):

1. Observation-level conformal (naive i.i.d. assumption across cycles)
2. Per-engine last-cycle conformal (15 independent engine endpoints — matches test structure!)
3. Per-engine max-residual conformal (conservative simultaneous engine-level bound)

Also records explicit documentation that FD001 official test was already observed
in Phase 1 and must NOT be presented as a newly unseen blind test set.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

from src.data.loader import load_subset
from src.evaluation.metrics import evaluate_conformal_interval
from src.features.engineering import build_last_observation_frame


def main() -> None:
    root = Path(".")
    sp = json.loads((root / "data/manifests/split_3way_FD001.json").read_text(encoding="utf-8"))
    cal_u = sp["calibration_units"]
    p2_dir = root / "models/artifacts/FD001_phase2"
    model_path = p2_dir / "xgboost.joblib"
    pipe_path = p2_dir / "feature_pipeline.joblib"

    model = joblib.load(model_path)
    pipe = joblib.load(pipe_path)
    rul_cap = 125
    alpha = 0.10

    train_full, test_raw, test_rul = load_subset(root / "data/raw", subset="FD001", rul_cap=rul_cap)
    ca_df = train_full[train_full["unit_nr"].isin(cal_u)].copy()
    X_ca, ca_f = pipe.transform_dataframe(ca_df, scale=True)
    y_ca_cap = ca_f["rul"].to_numpy(dtype=np.float64)
    p_ca = np.clip(model.predict(X_ca), 0.0, float(rul_cap))
    ca_f = ca_f.copy()
    ca_f["abs_res"] = np.abs(y_ca_cap - p_ca)

    # Official test (last cycle per engine)
    _, te_f = pipe.transform_dataframe(test_raw, scale=True)
    te_last = build_last_observation_frame(te_f)
    X_te_last = pipe.scaler.transform(te_last[pipe.feature_names].to_numpy(dtype=np.float32)).astype(np.float32)
    te_merged = te_last[["unit_nr", "cycle"]].merge(test_rul, on="unit_nr", how="inner")
    y_te_cap = te_merged["rul_true_capped"].to_numpy(dtype=np.float64)
    y_te_unc = te_merged["rul_true"].to_numpy(dtype=np.float64)
    p_te = np.clip(model.predict(X_te_last), 0.0, float(rul_cap))

    def conf_quantile(res: np.ndarray, a: float = alpha) -> float:
        n = len(res)
        lvl = min(1.0, np.ceil((n + 1) * (1.0 - a)) / n)
        return float(np.quantile(res, lvl))

    # 1. Naive observation-level (all 3,175 correlated rows)
    hw_obs = conf_quantile(ca_f["abs_res"].to_numpy())

    # 2. Per-engine last-cycle (15 independent engine endpoints)
    ca_last_res = ca_f.sort_values(["unit_nr", "cycle"]).groupby("unit_nr")["abs_res"].last().to_numpy()
    hw_last = conf_quantile(ca_last_res)

    # 3. Per-engine 90th-percentile residual (engine-grouped robust summary, 15 engines)
    ca_q90_res = ca_f.groupby("unit_nr")["abs_res"].quantile(0.90).to_numpy()
    hw_q90 = conf_quantile(ca_q90_res)

    # 4. Per-engine max residual (strict simultaneous bound, 15 engines)
    ca_max_res = ca_f.groupby("unit_nr")["abs_res"].max().to_numpy()
    hw_max = conf_quantile(ca_max_res)

    report = {
        "phase": "phase3_engine_aware_conformal_audit",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_audited": "models/artifacts/FD001_phase2/xgboost.joblib",
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "n_calibration_engines": len(cal_u),
        "n_calibration_observations": int(len(ca_f)),
        "nominal_coverage": 1.0 - alpha,
        "historical_test_reuse_disclosure": (
            "IMPORTANT: The official FD001 test partition (100 engines) was previously observed in Phase 1 "
            "and Phase 2 reports. Phase 3 metrics on FD001 test are historical benchmark comparisons, NOT a newly "
            "unseen blind test evaluation. Model-selection criteria are frozen to selection-val RMSE."
        ),
        "protocols": {
            "naive_observation_level": {
                "n_scores": int(len(ca_f)),
                "half_width_cycles": round(hw_obs, 3),
                "test_capped": evaluate_conformal_interval(y_te_cap, p_te, hw_obs),
                "test_uncapped": evaluate_conformal_interval(y_te_unc, p_te, hw_obs),
                "limitation": "Treats 3,175 autocorrelated cycles as independent; effective sample size is much smaller than n=3,175.",
            },
            "per_engine_last_cycle": {
                "n_scores": int(len(ca_last_res)),
                "half_width_cycles": round(hw_last, 3),
                "test_capped": evaluate_conformal_interval(y_te_cap, p_te, hw_last),
                "test_uncapped": evaluate_conformal_interval(y_te_unc, p_te, hw_last),
                "limitation": "Matches test structure (1 endpoint/engine), but n=15 engines gives high quantile variance; finite-sample level ceil(16*0.9)/15 = 1.0 (max of 15).",
            },
            "per_engine_q90_residual": {
                "n_scores": int(len(ca_q90_res)),
                "half_width_cycles": round(hw_q90, 3),
                "test_capped": evaluate_conformal_interval(y_te_cap, p_te, hw_q90),
                "test_uncapped": evaluate_conformal_interval(y_te_unc, p_te, hw_q90),
                "limitation": "Conservative engine-grouped bound using each engine's 90th-percentile error; wider intervals than naive obs-level.",
            },
            "per_engine_max_residual": {
                "n_scores": int(len(ca_max_res)),
                "half_width_cycles": round(hw_max, 3),
                "test_capped": evaluate_conformal_interval(y_te_cap, p_te, hw_max),
                "test_uncapped": evaluate_conformal_interval(y_te_unc, p_te, hw_max),
                "limitation": "Worst-case per-engine bound across full trajectories; very conservative (often overly wide for operational scheduling).",
            },
        },
    }
    out = root / "artifacts/evaluation/phase3_conformal_audit.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for k, v in report["protocols"].items():
        print(f"[conformal] {k:26s} | n={v['n_scores']:4d} | hw=±{v['half_width_cycles']:5.2f} cyc | test_cov(cap)={v['test_capped']['empirical_coverage']:.3f} | test_cov(unc)={v['test_uncapped']['empirical_coverage']:.3f}")
    print(f"[conformal] Saved -> {out}")


if __name__ == "__main__":
    main()
