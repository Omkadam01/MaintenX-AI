"""
MaintenX AI — Regression, Classification, NASA Asymmetric Score & Conformal Intervals.

NASA / PHM 2008 Asymmetric Scoring Function:
    d_i = y_pred_i - y_true_i
    score_i = exp(-d_i / 13) - 1   if d_i < 0   (early prediction)
            = exp( d_i / 10) - 1   if d_i >= 0  (late prediction; penalized harsher)
    S = sum_i(score_i)

Lower score is better (0 = perfect predictions).
Note: d_i is clipped to [-200, 200] only to guard against float overflow on broken baselines.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)


def nasa_phm_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the exact NASA/PHM 2008 asymmetric scoring function (lower is better)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    d = np.clip(y_pred - y_true, -200.0, 200.0)
    scores = np.where(d < 0.0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(scores))


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    score = nasa_phm_score(y_true, y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 and np.std(y_true) > 0 else 0.0,
        "nasa_score": score,
        "nasa_score_per_sample": float(score / max(1, len(y_true))),
        "bias_mean_error": float(np.mean(y_pred - y_true)),
        "n_samples": int(len(y_true)),
    }


def compute_rul_range_breakdown(y_true: np.ndarray, y_pred: np.ndarray) -> List[Dict]:
    """Break down regression errors across clinically meaningful RUL horizons."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    bins = [
        ("0-30 (Critical)", 0.0, 30.0),
        ("31-60 (Warning)", 30.0, 60.0),
        ("61-90 (Monitor)", 60.0, 90.0),
        ("91+ (Healthy)", 90.0, float("inf")),
    ]
    rows: List[Dict] = []
    for label, lo, hi in bins:
        mask = (y_true >= lo) & (y_true <= hi) if lo == 0.0 else (y_true > lo) & (y_true <= hi)
        if not np.any(mask):
            rows.append({"range": label, "count": 0, "mae": None, "rmse": None, "bias": None})
            continue
        yt, yp = y_true[mask], y_pred[mask]
        rows.append(
            {
                "range": label,
                "count": int(mask.sum()),
                "mae": float(mean_absolute_error(yt, yp)),
                "rmse": float(root_mean_squared_error(yt, yp)),
                "bias": float(np.mean(yp - yt)),
            }
        )
    return rows


def compute_classification_metrics(
    y_true_bin: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict:
    """Compute failure-risk binary classification metrics and alert error rates."""
    y_true_bin = np.asarray(y_true_bin, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred, labels=[0, 1]).ravel()
    false_alert_rate = float(fp / max(1, fp + tn))
    missed_alert_rate = float(fn / max(1, fn + tp))

    has_both = len(np.unique(y_true_bin)) > 1
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true_bin, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_bin, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_bin, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true_bin, y_prob)) if has_both else None,
        "roc_auc": float(roc_auc_score(y_true_bin, y_prob)) if has_both else None,
        "false_alert_rate": false_alert_rate,
        "missed_alert_rate": missed_alert_rate,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "positive_rate": float(np.mean(y_true_bin)),
        "n_samples": int(len(y_true_bin)),
    }


def calibrate_split_conformal(
    y_val_true: np.ndarray,
    y_val_pred: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """
    Split-conformal half-width quantile calibrated on validation residuals ONLY.

    Guarantees finite-sample marginal coverage >= 1 - alpha ONLY under exchangeability.
    Because industrial engines exhibit temporal correlation and potential distribution shift,
    we report empirical coverage honestly alongside this limitation.
    """
    residuals = np.abs(np.asarray(y_val_true, dtype=np.float64) - np.asarray(y_val_pred, dtype=np.float64))
    n = len(residuals)
    if n == 0:
        raise ValueError("Cannot calibrate conformal interval on empty residuals.")
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    q_hat = float(np.quantile(residuals, level))
    return q_hat


def evaluate_conformal_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    half_width: float,
    clip_min: float = 0.0,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    lower = np.maximum(clip_min, y_pred - half_width)
    upper = y_pred + half_width
    covered = (y_true >= lower) & (y_true <= upper)
    return {
        "half_width_cycles": float(half_width),
        "mean_interval_width_cycles": float(np.mean(upper - lower)),
        "empirical_coverage": float(np.mean(covered)),
        "n_samples": int(len(y_true)),
    }


def select_validation_threshold(
    y_val_bin: np.ndarray,
    y_val_prob: np.ndarray,
    beta: float = 1.0,
) -> float:
    """Select probability threshold on validation data maximizing F_beta score."""
    best_t = 0.5
    best_score = -1.0
    b2 = beta * beta
    for t in np.linspace(0.05, 0.95, 91):
        yp = (y_val_prob >= t).astype(int)
        p = precision_score(y_val_bin, yp, zero_division=0)
        r = recall_score(y_val_bin, yp, zero_division=0)
        denom = b2 * p + r
        fb = (1 + b2) * p * r / denom if denom > 0 else 0.0
        if fb > best_score:
            best_score = fb
            best_t = float(t)
    return best_t
