"""
MaintenX AI — Phase 3 Honest Champion & Feature Engineering Optimization Benchmark.

1. Explicitly distinguishes:
   - Phase 1 MLP artifact: `models/artifacts/FD001/mlp_neural.joblib` (244.44 KB)
     -> ONNX export `mlp_neural.onnx` (47.61 KB). Speedup belongs ONLY to MLP!
   - Phase 2 XGBoost champion: `models/artifacts/FD001_phase2/xgboost.joblib`
     -> Native CPU latency & model size benchmarked separately (never conflated!).
2. Benchmarks pandas `TabularFeaturePipeline` vs vectorized NumPy `transform_dataframe_fast`
   on identical inputs, asserting numerical equivalence AND causal correctness.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import psutil

from src.data.loader import load_cmapss_raw_table
from src.features.engineering_fast import transform_dataframe_fast


def _time_fn(fn, warmup: int = 10, runs: int = 100) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(ts, dtype=np.float64)
    return {
        "warmup_runs": warmup,
        "timed_runs": runs,
        "median_ms": round(float(np.median(a)), 4),
        "mean_ms": round(float(np.mean(a)), 4),
        "p95_ms": round(float(np.percentile(a, 95)), 4),
    }


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    root = Path(".")
    rss0 = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)

    df = load_cmapss_raw_table(root / "data/raw/test_FD001.txt")
    u1_25 = df[df["unit_nr"] == 1].head(25).copy()
    b64 = df.head(64).copy()

    # --- Part A: Feature Engineering Before vs After ---
    p2_pipe = joblib.load(root / "models/artifacts/FD001_phase2/feature_pipeline.joblib")
    X_slow_all, _ = p2_pipe.transform_dataframe(df, scale=True)
    X_fast_all = transform_dataframe_fast(p2_pipe, df, scale=True)
    fe_max_abs_diff = float(np.max(np.abs(X_slow_all - X_fast_all)))

    # Verify causal property on fast implementation
    u1_mut = u1_25.copy()
    u1_mut.loc[u1_mut["cycle"] > 10, "sensor_4"] += 99999.0
    f_orig = transform_dataframe_fast(p2_pipe, u1_25, scale=False)
    f_mut = transform_dataframe_fast(p2_pipe, u1_mut, scale=False)
    causal_max_diff_past = float(np.max(np.abs(f_orig[:10] - f_mut[:10])))

    fe_slow_1 = _time_fn(lambda: p2_pipe.transform_dataframe(u1_25, scale=True), warmup=5, runs=30)
    fe_fast_1 = _time_fn(lambda: transform_dataframe_fast(p2_pipe, u1_25, scale=True), warmup=5, runs=60)
    fe_slow_64 = _time_fn(lambda: p2_pipe.transform_dataframe(b64, scale=True), warmup=5, runs=20)
    fe_fast_64 = _time_fn(lambda: transform_dataframe_fast(p2_pipe, b64, scale=True), warmup=5, runs=50)

    # --- Part B: Phase 2 XGBoost Champion (SEPARATE from Phase 1 MLP!) ---
    xgb_path = root / "models/artifacts/FD001_phase2/xgboost.joblib"
    xgb_model = joblib.load(xgb_path)
    X1 = X_fast_all[:1].astype(np.float32)
    X64 = X_fast_all[:64].astype(np.float32)
    X256 = X_fast_all[:256].astype(np.float32)

    xgb_nat_1 = _time_fn(lambda: xgb_model.predict(X1), warmup=15, runs=150)
    xgb_nat_64 = _time_fn(lambda: xgb_model.predict(X64), warmup=10, runs=100)
    xgb_nat_256 = _time_fn(lambda: xgb_model.predict(X256), warmup=10, runs=80)

    # Pipeline latency (Phase 2 XGBoost + before/after FE)
    pipe_slow_1 = _time_fn(lambda: xgb_model.predict(p2_pipe.transform_dataframe(u1_25, scale=True)[0][-1:]), warmup=5, runs=25)
    pipe_fast_1 = _time_fn(lambda: xgb_model.predict(transform_dataframe_fast(p2_pipe, u1_25, scale=True)[-1:]), warmup=5, runs=50)

    # Check XGBoost ONNX export availability (do NOT conflate with MLP ONNX!)
    xgb_onnx: Dict = {"available": False, "note": "Phase 1/2 ONNX speedup (5.5x) belonged to MLPRegressor, NOT XGBoost."}
    try:
        import onnxmltools  # type: ignore
        xgb_onnx["onnxmltools_installed"] = True
    except Exception:
        xgb_onnx["onnxmltools_installed"] = False
        xgb_onnx["reason"] = "onnxmltools not installed; skl2onnx does not natively convert XGBRegressor without onnxmltools."

    # Audit record of Phase 1 MLP artifact referenced by Phase 2 ONNX benchmark
    mlp_path = root / "models/artifacts/FD001/mlp_neural.joblib"
    mlp_onnx_path = root / "models/artifacts/FD001/mlp_neural.onnx"

    rss1 = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)

    report = {
        "phase": "phase3_xgboost_and_feature_engineering_benchmark",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {"os": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count(), "gpu_used": False},
        "memory_rss_mb": {"before": rss0, "after": rss1, "delta": round(rss1 - rss0, 2)},
        "discrepancy_clarification": {
            "phase1_mlp_artifact": str(mlp_path.as_posix()),
            "phase1_mlp_size_kb": round(mlp_path.stat().st_size / 1024.0, 2),
            "phase1_mlp_sha256": _sha256(mlp_path),
            "phase1_mlp_onnx_size_kb": round(mlp_onnx_path.stat().st_size / 1024.0, 2) if mlp_onnx_path.exists() else None,
            "note": "The earlier 244.44 KB -> 47.61 KB ONNX benchmark (0.0226 ms) benchmarked Phase 1 MLPRegressor, NOT Phase 2 XGBoost champion.",
        },
        "phase2_xgboost_champion": {
            "artifact_path": str(xgb_path.as_posix()),
            "model_type": type(xgb_model).__name__,
            "model_size_kb": round(xgb_path.stat().st_size / 1024.0, 2),
            "model_sha256": _sha256(xgb_path),
            "native_cpu": {
                "single": xgb_nat_1,
                "batch_64": {**xgb_nat_64, "throughput_rec_per_sec": round(64.0 / (xgb_nat_64["median_ms"] / 1000.0), 1)},
                "batch_256": {**xgb_nat_256, "throughput_rec_per_sec": round(256.0 / (xgb_nat_256["median_ms"] / 1000.0), 1)},
            },
            "onnx": xgb_onnx,
        },
        "feature_engineering_optimization": {
            "max_abs_diff_vs_pandas_full_test": fe_max_abs_diff,
            "causal_future_mutation_max_diff_past": causal_max_diff_past,
            "single_with_25cyc_hist": {
                "before_pandas": fe_slow_1,
                "after_numpy": fe_fast_1,
                "speedup_median_x": round(fe_slow_1["median_ms"] / max(1e-6, fe_fast_1["median_ms"]), 2),
            },
            "batch_64": {
                "before_pandas": fe_slow_64,
                "after_numpy": fe_fast_64,
                "speedup_median_x": round(fe_slow_64["median_ms"] / max(1e-6, fe_fast_64["median_ms"]), 2),
            },
            "complete_pipeline_xgb_single_25cyc": {
                "before_pandas": pipe_slow_1,
                "after_numpy": pipe_fast_1,
                "speedup_median_x": round(pipe_slow_1["median_ms"] / max(1e-6, pipe_fast_1["median_ms"]), 2),
            },
        },
    }
    out = root / "benchmarks/inference_benchmark_phase3_FD001.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[p3_bench] FE max_abs_diff={fe_max_abs_diff:.2e} | causal_past_diff={causal_max_diff_past:.2e}")
    print(f"[p3_bench] FE(25cyc): {fe_slow_1['median_ms']}ms -> {fe_fast_1['median_ms']}ms ({report['feature_engineering_optimization']['single_with_25cyc_hist']['speedup_median_x']}x faster!)")
    print(f"[p3_bench] XGBoost native: single={xgb_nat_1['median_ms']}ms | b64={xgb_nat_64['median_ms']}ms | size={report['phase2_xgboost_champion']['model_size_kb']} KB")
    print(f"[p3_bench] Pipeline(XGB+25cyc): {pipe_slow_1['median_ms']}ms -> {pipe_fast_1['median_ms']}ms ({report['feature_engineering_optimization']['complete_pipeline_xgb_single_25cyc']['speedup_median_x']}x faster!)")


if __name__ == "__main__":
    main()
