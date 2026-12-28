"""
MaintenX AI — Causal Feature Engineering & Sequence Builder.

Leakage guarantees:
1. All rolling aggregations and diffs are computed per `unit_nr` strictly backward
   in time (using current and historical cycles only).
2. Feature selection (dropping constant / near-constant sensors) and scaling
   (`StandardScaler`) are fit ONLY on the development training split.
3. No `rul`, `rul_uncapped`, or engine end-of-life statistics ever enter features.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data.loader import OP_SETTING_COLS, SENSOR_COLS

FORBIDDEN_FEATURE_COLS = {"rul", "rul_uncapped", "rul_true", "rul_true_capped", "max_cycle"}


def _validate_no_forbidden(cols: List[str]) -> None:
    bad = [c for c in cols if c in FORBIDDEN_FEATURE_COLS]
    if bad:
        raise ValueError(f"Leakage detected! Forbidden target columns in features: {bad}")


def add_causal_time_series_features(
    df: pd.DataFrame,
    base_sensors: List[str],
    rolling_windows: List[int] = (5, 10, 20),
    include_cycle: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Create strictly causal time-series features per engine (`unit_nr`).

    For each informative sensor s and window w:
      - s_rmean_{w}: causal rolling mean (min_periods=1)
      - s_rstd_{w}: causal rolling std (min_periods=1, filled with 0 at t=1)
    Plus:
      - s_delta_1: difference from previous cycle (0 at t=1)
      - s_delta_5: difference from 5 cycles ago (0 when insufficient history)
      - s_ewm_10: causal exponentially weighted mean (span=10)
    And optionally:
      - cycle_norm_proxy: raw `cycle` count (observable at inference time!)
    """
    if df.empty:
        return df.copy(), []

    work = df.sort_values(["unit_nr", "cycle"]).copy()
    grouped = work.groupby("unit_nr", sort=False)

    new_cols: Dict[str, pd.Series] = {}
    engineered_names: List[str] = []

    if include_cycle:
        new_cols["cycle_elapsed"] = work["cycle"].astype(float)
        engineered_names.append("cycle_elapsed")

    for s in base_sensors:
        grp_s = grouped[s]
        for w in rolling_windows:
            rmean_name = f"{s}_rmean_{w}"
            rstd_name = f"{s}_rstd_{w}"
            rmean = grp_s.transform(lambda x, _w=w: x.rolling(window=_w, min_periods=1).mean())
            rstd = grp_s.transform(lambda x, _w=w: x.rolling(window=_w, min_periods=1).std().fillna(0.0))
            new_cols[rmean_name] = rmean
            new_cols[rstd_name] = rstd
            engineered_names.extend([rmean_name, rstd_name])

        d1_name = f"{s}_delta_1"
        d5_name = f"{s}_delta_5"
        ewm_name = f"{s}_ewm_10"
        new_cols[d1_name] = grp_s.diff(1).fillna(0.0)
        new_cols[d5_name] = grp_s.diff(5).fillna(0.0)
        new_cols[ewm_name] = grp_s.transform(lambda x: x.ewm(span=10, adjust=False).mean())
        engineered_names.extend([d1_name, d5_name, ewm_name])

    extra_df = pd.DataFrame(new_cols, index=work.index)
    out = pd.concat([work, extra_df], axis=1)
    _validate_no_forbidden(engineered_names)
    return out, engineered_names


@dataclass
class TabularFeaturePipeline:
    """Fit-on-train-only feature pipeline for tabular RUL and risk models."""

    rolling_windows: List[int] = field(default_factory=lambda: [5, 10, 20])
    near_constant_std_threshold: float = 1e-6
    include_cycle: bool = True

    dropped_raw_cols: List[str] = field(default_factory=list)
    active_raw_op_cols: List[str] = field(default_factory=list)
    active_raw_sensor_cols: List[str] = field(default_factory=list)
    feature_names: List[str] = field(default_factory=list)
    scaler: Optional[StandardScaler] = None
    is_fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> "TabularFeaturePipeline":
        """Learn constant-column drops and feature scaling on train_df ONLY."""
        self.dropped_raw_cols = []
        self.active_raw_op_cols = []
        self.active_raw_sensor_cols = []

        for col in OP_SETTING_COLS:
            if float(train_df[col].std()) <= self.near_constant_std_threshold:
                self.dropped_raw_cols.append(col)
            else:
                self.active_raw_op_cols.append(col)

        for col in SENSOR_COLS:
            if float(train_df[col].std()) <= self.near_constant_std_threshold:
                self.dropped_raw_cols.append(col)
            else:
                self.active_raw_sensor_cols.append(col)

        feat_df, eng_cols = add_causal_time_series_features(
            train_df,
            base_sensors=self.active_raw_sensor_cols,
            rolling_windows=self.rolling_windows,
            include_cycle=self.include_cycle,
        )
        self.feature_names = self.active_raw_op_cols + self.active_raw_sensor_cols + eng_cols
        _validate_no_forbidden(self.feature_names)

        X_raw = feat_df[self.feature_names].to_numpy(dtype=np.float32)
        if not np.isfinite(X_raw).all():
            raise ValueError("Non-finite values found in engineered training features.")

        self.scaler = StandardScaler()
        self.scaler.fit(X_raw)
        self.is_fitted = True
        return self

    def transform_dataframe(self, df: pd.DataFrame, scale: bool = True) -> Tuple[np.ndarray, pd.DataFrame]:
        """Transform a dataset with the fitted pipeline (no refitting)."""
        if not self.is_fitted or self.scaler is None:
            raise RuntimeError("TabularFeaturePipeline must be fitted before transform.")

        feat_df, _ = add_causal_time_series_features(
            df,
            base_sensors=self.active_raw_sensor_cols,
            rolling_windows=self.rolling_windows,
            include_cycle=self.include_cycle,
        )
        X = feat_df[self.feature_names].to_numpy(dtype=np.float32)
        if not np.isfinite(X).all():
            raise ValueError("Non-finite values found during feature transformation.")
        if scale:
            X = self.scaler.transform(X).astype(np.float32)
        return X, feat_df

    def get_metadata(self) -> Dict:
        return {
            "rolling_windows": list(self.rolling_windows),
            "near_constant_std_threshold": self.near_constant_std_threshold,
            "include_cycle": self.include_cycle,
            "dropped_raw_cols": list(self.dropped_raw_cols),
            "active_raw_op_cols": list(self.active_raw_op_cols),
            "active_raw_sensor_cols": list(self.active_raw_sensor_cols),
            "n_features": len(self.feature_names),
            "feature_names": list(self.feature_names),
        }


def build_last_observation_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return the final available row per engine (after sorting by unit_nr, cycle)."""
    return (
        df.sort_values(["unit_nr", "cycle"])
        .groupby("unit_nr", sort=True)
        .tail(1)
        .reset_index(drop=True)
    )


def build_causal_sequence_windows(
    feat_df: pd.DataFrame,
    feature_cols: List[str],
    scaler: StandardScaler,
    seq_len: int = 30,
    last_only: bool = False,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Build strictly causal fixed-length sequences [N, seq_len, C] that NEVER cross
    engine boundaries. Short initial prefixes are left-padded by repeating the
    engine's earliest observed state (causal edge-padding).
    """
    X_list: List[np.ndarray] = []
    meta_rows: List[int] = []

    for _, grp in feat_df.sort_values(["unit_nr", "cycle"]).groupby("unit_nr", sort=True):
        vals = scaler.transform(grp[feature_cols].to_numpy(dtype=np.float32)).astype(np.float32)
        n = len(vals)
        indices = [n - 1] if last_only else list(range(n))
        for idx in indices:
            start = idx - seq_len + 1
            if start < 0:
                pad = np.repeat(vals[:1], repeats=-start, axis=0)
                window = np.vstack([pad, vals[: idx + 1]])
            else:
                window = vals[start : idx + 1]
            X_list.append(window)
            meta_rows.append(grp.index[idx])

    X_seq = np.stack(X_list, axis=0).astype(np.float32)
    meta_df = feat_df.loc[meta_rows].reset_index(drop=True)
    return X_seq, meta_df
