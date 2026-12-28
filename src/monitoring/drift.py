"""
MaintenX AI — Statistical Data & Prediction Drift Detection.

Distinguishes clearly between:
1. Input data drift (sensor/op distribution shift vs. dev-train reference)
2. Prediction drift (shift in predicted RUL distribution)
3. Confirmed model performance degradation (REQUIRES ground-truth labels!)
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.stats import ks_2samp


def population_stability_index(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 5 or len(cur) < 5:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)

    eps = 1e-4
    ref_pct = np.clip(ref_hist / max(1, len(ref)), eps, 1.0)
    cur_pct = np.clip(cur_hist / max(1, len(cur)), eps, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def evaluate_input_drift(
    reference_samples: Dict[str, List[float]],
    current_samples: Dict[str, List[float]],
    ks_alpha: float = 0.01,
    psi_warning: float = 0.10,
    psi_critical: float = 0.25,
) -> Dict:
    """Run two-sample KS test and PSI across all monitored sensor/op features."""
    feature_reports: List[Dict] = []
    drifted_count = 0
    warning_count = 0

    for col, ref_vals in reference_samples.items():
        if col not in current_samples:
            continue
        ref = np.asarray(ref_vals, dtype=np.float64)
        cur = np.asarray(current_samples[col], dtype=np.float64)
        if len(cur) < 5 or np.std(ref) == 0.0:
            continue
        ks_stat, p_val = ks_2samp(ref, cur)
        psi = population_stability_index(ref, cur)
        if psi >= psi_critical or (p_val < ks_alpha and psi >= psi_warning):
            status = "critical_drift"
            drifted_count += 1
        elif psi >= psi_warning or p_val < ks_alpha:
            status = "warning_drift"
            warning_count += 1
        else:
            status = "stable"

        feature_reports.append(
            {
                "feature": col,
                "ref_mean": round(float(np.mean(ref)), 4),
                "cur_mean": round(float(np.mean(cur)), 4),
                "ref_std": round(float(np.std(ref)), 4),
                "cur_std": round(float(np.std(cur)), 4),
                "mean_shift_sigma": round(float((np.mean(cur) - np.mean(ref)) / max(1e-9, np.std(ref))), 3),
                "ks_statistic": round(float(ks_stat), 4),
                "ks_p_value": float(p_val),
                "psi": round(float(psi), 4),
                "status": status,
            }
        )

    feature_reports.sort(key=lambda d: d["psi"], reverse=True)
    overall = "critical_drift" if drifted_count > 0 else ("warning_drift" if warning_count > 0 else "stable")
    return {
        "drift_type": "input_data_drift",
        "overall_status": overall,
        "features_evaluated": len(feature_reports),
        "features_warning": warning_count,
        "features_critical": drifted_count,
        "note": (
            "Input data drift indicates sensor distribution shift relative to dev-train reference. "
            "It does NOT automatically confirm degraded model accuracy; ground-truth labels are required to measure performance degradation."
        ),
        "features": feature_reports,
    }
