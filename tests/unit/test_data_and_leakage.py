"""Unit tests for dataset loading, leakage prevention, causal features, metrics, and drift."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loader import OP_SETTING_COLS, SENSOR_COLS, compute_train_rul, load_subset
from src.data.split import create_engine_grouped_split
from src.evaluation.metrics import (
    calibrate_split_conformal,
    compute_regression_metrics,
    evaluate_conformal_interval,
    nasa_phm_score,
)
from src.features.engineering import (
    FORBIDDEN_FEATURE_COLS,
    TabularFeaturePipeline,
    add_causal_time_series_features,
    build_causal_sequence_windows,
)
from src.monitoring.drift import evaluate_input_drift, population_stability_index


def _make_synthetic_engines(n_engines: int = 20, cycles: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for u in range(1, n_engines + 1):
        t_len = cycles + (u % 10)
        for c in range(1, t_len + 1):
            row = {
                "unit_nr": u,
                "cycle": c,
                "op_setting_1": float(rng.normal(0, 0.001)),
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
            }
            for s in SENSOR_COLS:
                if s in ("sensor_1", "sensor_5"):
                    row[s] = 518.67  # constant sensor
                else:
                    row[s] = float(100.0 + 0.1 * c + rng.normal(0, 0.5))
            rows.append(row)
    df = pd.DataFrame(rows)
    df["rul_uncapped"] = compute_train_rul(df, rul_cap=None)
    df["rul"] = compute_train_rul(df, rul_cap=125)
    return df


def test_engine_grouped_split_has_zero_overlap():
    df = _make_synthetic_engines(24, 30)
    tr, va = create_engine_grouped_split(df, val_fraction=0.25, random_seed=42)
    assert len(set(tr).intersection(set(va))) == 0
    assert len(tr) + len(va) == 24


def test_rul_target_derivation_and_cap():
    df = _make_synthetic_engines(3, 150)
    u1 = df[df["unit_nr"] == 1].sort_values("cycle")
    assert u1["rul_uncapped"].iloc[-1] == 0.0
    assert u1["rul_uncapped"].iloc[0] == u1["cycle"].max() - 1
    assert u1["rul"].max() <= 125.0


def test_causal_features_never_depend_on_future_cycles():
    df = _make_synthetic_engines(2, 25)
    base_sensors = ["sensor_2", "sensor_3", "sensor_4"]
    out_orig, eng_cols = add_causal_time_series_features(df, base_sensors=base_sensors, rolling_windows=[5, 10])

    # Mutate FUTURE cycles (cycle > 10) drastically for engine 1
    df_mut = df.copy()
    mask_future = (df_mut["unit_nr"] == 1) & (df_mut["cycle"] > 10)
    df_mut.loc[mask_future, base_sensors] += 99999.0
    out_mut, _ = add_causal_time_series_features(df_mut, base_sensors=base_sensors, rolling_windows=[5, 10])

    # Past cycles (cycle <= 10) MUST be bit-for-bit identical!
    past_orig = out_orig[(out_orig["unit_nr"] == 1) & (out_orig["cycle"] <= 10)][eng_cols].to_numpy()
    past_mut = out_mut[(out_mut["unit_nr"] == 1) & (out_mut["cycle"] <= 10)][eng_cols].to_numpy()
    np.testing.assert_allclose(past_orig, past_mut, rtol=0.0, atol=0.0)


def test_pipeline_drops_constants_and_forbids_targets():
    df = _make_synthetic_engines(10, 20)
    pipe = TabularFeaturePipeline(rolling_windows=[5]).fit(df)
    assert "sensor_1" in pipe.dropped_raw_cols
    assert "op_setting_3" in pipe.dropped_raw_cols
    assert len(set(pipe.feature_names).intersection(FORBIDDEN_FEATURE_COLS)) == 0
    X, _ = pipe.transform_dataframe(df, scale=True)
    assert np.isfinite(X).all()
    assert X.shape == (len(df), len(pipe.feature_names))


def test_sequence_windows_do_not_cross_engine_boundaries():
    df = _make_synthetic_engines(3, 12)
    pipe = TabularFeaturePipeline(rolling_windows=[5]).fit(df)
    raw_cols = pipe.active_raw_op_cols + pipe.active_raw_sensor_cols
    X_seq, meta = build_causal_sequence_windows(df, raw_cols, pipe.scaler.__class__().fit(df[raw_cols]), seq_len=10, last_only=True)
    assert X_seq.shape[0] == 3
    assert X_seq.shape[1] == 10
    assert list(meta["unit_nr"]) == [1, 2, 3]


def test_nasa_phm_score_asymmetry():
    y_true = np.array([50.0])
    # Early prediction (-10) must be penalized LESS than late prediction (+10)
    early = nasa_phm_score(y_true, np.array([40.0]))
    late = nasa_phm_score(y_true, np.array([60.0]))
    assert 0.0 < early < late
    assert nasa_phm_score(y_true, y_true) == pytest.approx(0.0)


def test_conformal_interval_coverage():
    rng = np.random.default_rng(7)
    y_val = rng.uniform(0, 100, size=200)
    y_pred = y_val + rng.normal(0, 5, size=200)
    hw = calibrate_split_conformal(y_val, y_pred, alpha=0.10)
    ev = evaluate_conformal_interval(y_val, y_pred, hw)
    assert ev["empirical_coverage"] >= 0.88


def test_drift_detector_distinguishes_stable_and_shifted():
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=1000)
    same = rng.normal(0.0, 1.0, size=1000)
    shifted = rng.normal(3.0, 1.0, size=1000)
    assert population_stability_index(ref, same) < 0.10
    assert population_stability_index(ref, shifted) > 0.25

    rep_ok = evaluate_input_drift({"sensor_2": ref.tolist()}, {"sensor_2": same.tolist()})
    rep_bad = evaluate_input_drift({"sensor_2": ref.tolist()}, {"sensor_2": shifted.tolist()})
    assert rep_ok["overall_status"] == "stable"
    assert rep_bad["overall_status"] == "critical_drift"


@pytest.mark.skipif(not Path("data/raw/train_FD001.txt").exists(), reason="FD001 raw data not present")
def test_real_fd001_schema_and_alignment():
    tr, te, rul = load_subset(Path("data/raw"), subset="FD001", rul_cap=125)
    assert tr["unit_nr"].nunique() == 100
    assert te["unit_nr"].nunique() == 100
    assert len(rul) == 100
    assert "rul" not in te.columns
    assert int(tr[OP_SETTING_COLS + SENSOR_COLS].isna().sum().sum()) == 0
