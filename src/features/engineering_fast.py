"""
MaintenX AI — Vectorized NumPy Causal Feature Engineering (Phase 3 Optimization).

Replaces slow pandas `groupby().transform(lambda x: x.rolling(...))` with pure
NumPy cumulative-sum / sliding-window computations per engine (`unit_nr`).
Strictly causal: depends ONLY on current and historical cycles of the SAME engine.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from src.features.engineering import TabularFeaturePipeline


def _causal_rolling_mean_std_1d(arr: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """O(N) shift-centered causal rolling mean and sample std (ddof=1, 0 at t=0) matching pandas min_periods=1."""
    n = len(arr)
    x_raw = arr.astype(np.float64, copy=False)
    # Shift by first element to prevent catastrophic cancellation on large-offset sensors (e.g., Nc ~ 9046)
    shift = float(x_raw[0])
    x = x_raw - shift
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(x, out=csum[1:])
    csum2 = np.empty(n + 1, dtype=np.float64)
    csum2[0] = 0.0
    np.cumsum(x * x, out=csum2[1:])

    idx = np.arange(1, n + 1, dtype=np.int64)
    starts = np.maximum(0, idx - window)
    counts = (idx - starts).astype(np.float64)
    sums = csum[idx] - csum[starts]
    sums2 = csum2[idx] - csum2[starts]

    mean = (sums / counts) + shift
    var_num = np.maximum(0.0, sums2 - (sums * sums) / counts)
    std = np.zeros(n, dtype=np.float64)
    gt1 = counts > 1.0
    std[gt1] = np.sqrt(var_num[gt1] / (counts[gt1] - 1.0))
    return mean, std


def _causal_ewm_1d(arr: np.ndarray, span: int = 10) -> np.ndarray:
    """Exact pandas `ewm(span=10, adjust=False).mean()` in a tight float64 loop."""
    n = len(arr)
    alpha = 2.0 / (span + 1.0)
    one_m = 1.0 - alpha
    out = np.empty(n, dtype=np.float64)
    prev = float(arr[0])
    out[0] = prev
    for i in range(1, n):
        prev = alpha * float(arr[i]) + one_m * prev
        out[i] = prev
    return out


def transform_dataframe_fast(
    pipe: TabularFeaturePipeline,
    df: pd.DataFrame,
    scale: bool = True,
) -> np.ndarray:
    """
    Fast vectorized NumPy implementation producing the EXACT same feature columns
    and ordering as `TabularFeaturePipeline.transform_dataframe`.
    """
    if not pipe.is_fitted or pipe.scaler is None:
        raise RuntimeError("TabularFeaturePipeline must be fitted before transform.")

    work = df.sort_values(["unit_nr", "cycle"], kind="mergesort")
    units = work["unit_nr"].to_numpy()
    cycles = work["cycle"].to_numpy(dtype=np.float64)
    n_rows = len(work)
    n_feats = len(pipe.feature_names)
    out = np.empty((n_rows, n_feats), dtype=np.float32)

    # Column layout mirrors TabularFeaturePipeline.feature_names exactly:
    # active_raw_op_cols + active_raw_sensor_cols + [cycle_elapsed] + per-sensor engineered cols
    col_offset = 0
    for c in pipe.active_raw_op_cols:
        out[:, col_offset] = work[c].to_numpy(dtype=np.float32)
        col_offset += 1

    sensor_arrays = [work[s].to_numpy(dtype=np.float64) for s in pipe.active_raw_sensor_cols]
    for arr in sensor_arrays:
        out[:, col_offset] = arr.astype(np.float32)
        col_offset += 1

    if pipe.include_cycle:
        out[:, col_offset] = cycles.astype(np.float32)
        col_offset += 1

    # Identify contiguous engine boundaries once
    change_idx = np.flatnonzero(units[1:] != units[:-1]) + 1
    boundaries = np.concatenate(([0], change_idx, [n_rows]))
    windows = list(pipe.rolling_windows)

    for arr in sensor_arrays:
        n_w = len(windows)
        stride = 2 * n_w + 3
        for bi in range(len(boundaries) - 1):
            a, b = int(boundaries[bi]), int(boundaries[bi + 1])
            seg = arr[a:b]
            k = 0
            for w in windows:
                rm, rs = _causal_rolling_mean_std_1d(seg, w)
                out[a:b, col_offset + k] = rm.astype(np.float32)
                out[a:b, col_offset + k + 1] = rs.astype(np.float32)
                k += 2
            # delta_1
            d1 = np.zeros(len(seg), dtype=np.float64)
            if len(seg) > 1:
                d1[1:] = seg[1:] - seg[:-1]
            # delta_5
            d5 = np.zeros(len(seg), dtype=np.float64)
            if len(seg) > 5:
                d5[5:] = seg[5:] - seg[:-5]
            ewm = _causal_ewm_1d(seg, span=10)
            out[a:b, col_offset + k] = d1.astype(np.float32)
            out[a:b, col_offset + k + 1] = d5.astype(np.float32)
            out[a:b, col_offset + k + 2] = ewm.astype(np.float32)
        col_offset += stride

    if scale:
        out = pipe.scaler.transform(out).astype(np.float32)
    return out
