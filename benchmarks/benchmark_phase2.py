"""
MaintenX AI — Phase 2 Detailed Latency, Memory & ONNX Equivalence Benchmark.

Separately measures:
1. Feature-engineering latency (`TabularFeaturePipeline.transform_dataframe`)
2. Model-only prediction latency (native joblib CPU vs ONNX Runtime CPU)
3. Complete inference pipeline latency (feature eng + model predict)
4. End-to-end HTTP API latency (`POST /api/v1/predict/rul` via TestClient)
"""

from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import app
from src.data.loader import load_cmapss_raw_table
from src.features.engineering import TabularFeaturePipeline


def _rss_mb() -> float | None:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return None


def _time_fn(fn, warmup: int = 10, runs: int = 100) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    arr = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        arr.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(arr, dtype=np.float64)
    return {
        "warmup_runs": warmup,
        "timed_runs": runs,
        "median_ms": round(float(np.median(a)), 4),
        "mean_ms": round(float(np.mean(a)), 4),
        "p95_ms": round(float(np.percentile(a, 95)), 4),
    }


def main(subset: str = "FD001") -> None:
    meta = json.loads((Path("models/artifacts") / subset / "champion_metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(meta["model_artifact_path"])
    pipe: TabularFeaturePipeline = joblib.load(meta["pipeline_artifact_path"])

    test_df = load_cmapss_raw_table(Path("data/raw") / f"test_{subset}.txt")
    u1_25 = test_df[test_df["unit_nr"] == 1].head(25).copy()
    u_batch64 = test_df.head(64).copy()

    rss_before = _rss_mb()
    X_all, _ = pipe.transform_dataframe(test_df, scale=True)
    X_1 = X_all[:1].astype(np.float32)
    X_64 = X_all[:64].astype(np.float32)
    X_256 = X_all[:256].astype(np.float32)

    # 1. Feature-engineering latency
    fe_single_hist = _time_fn(lambda: pipe.transform_dataframe(u1_25, scale=True), warmup=5, runs=40)
    fe_batch64 = _time_fn(lambda: pipe.transform_dataframe(u_batch64, scale=True), warmup=5, runs=30)

    # 2. Model-only prediction latency (native joblib)
    m_single = _time_fn(lambda: model.predict(X_1), warmup=15, runs=150)
    m_b64 = _time_fn(lambda: model.predict(X_64), warmup=10, runs=100)
    m_b256 = _time_fn(lambda: model.predict(X_256), warmup=10, runs=80)

    # 3. Complete pipeline latency (FE + model predict)
    def full_pipe_single():
        X, _ = pipe.transform_dataframe(u1_25, scale=True)
        return model.predict(X[-1:])

    def full_pipe_b64():
        X, _ = pipe.transform_dataframe(u_batch64, scale=True)
        return model.predict(X)

    full_single = _time_fn(full_pipe_single, warmup=5, runs=40)
    full_b64 = _time_fn(full_pipe_b64, warmup=5, runs=30)

    # 4. ONNX Runtime export + numerical equivalence
    onnx_report: Dict = {"available": False}
    try:
        import onnxruntime as ort
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType

        onnx_path = Path(meta["model_artifact_path"]).with_suffix(".onnx")
        onnx_model = convert_sklearn(model, initial_types=[("float_input", FloatTensorType([None, X_all.shape[1]]))])
        onnx_path.write_bytes(onnx_model.SerializeToString())

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        onnx_single = _time_fn(lambda: sess.run(None, {in_name: X_1}), warmup=15, runs=150)
        onnx_b64 = _time_fn(lambda: sess.run(None, {in_name: X_64}), warmup=10, runs=100)
        onnx_b256 = _time_fn(lambda: sess.run(None, {in_name: X_256}), warmup=10, runs=80)

        p_nat = np.asarray(model.predict(X_256), dtype=np.float64).ravel()
        p_onx = np.asarray(sess.run(None, {in_name: X_256})[0], dtype=np.float64).ravel()
        max_diff = float(np.max(np.abs(p_nat - p_onx)))

        onnx_report = {
            "available": True,
            "onnx_path": str(onnx_path.as_posix()),
            "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
            "single_record": onnx_single,
            "batch_64": {**onnx_b64, "throughput_rec_per_sec": round(64.0 / (onnx_b64["median_ms"] / 1000.0), 1)},
            "batch_256": {**onnx_b256, "throughput_rec_per_sec": round(256.0 / (onnx_b256["median_ms"] / 1000.0), 1)},
            "max_abs_diff_vs_native": max_diff,
            "equivalent_within_1e-3": bool(max_diff <= 1e-3),
        }
    except Exception as exc:
        onnx_report = {"available": False, "reason": str(exc)}

    # 5. End-to-end HTTP API latency (skip TestClient conflict if called with --no-http)
    import sys
    if "--no-http" in sys.argv:
        http_single = {"skipped": True, "reason": "run separately via --http-only to avoid ORT/TestClient process conflict"}
    else:
        obs_list = u1_25.to_dict(orient="records")
        payload = {"observation": obs_list[-1], "history": obs_list[:-1], "source": "benchmark"}
        with TestClient(app) as client:
            http_single = _time_fn(lambda: client.post("/api/v1/predict/rul", json=payload), warmup=3, runs=20)

    rss_after = _rss_mb()
    report = {
        "phase": "phase2_split_benchmark",
        "subset": subset,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": meta["version"],
        "model_size_kb": round(Path(meta["model_artifact_path"]).stat().st_size / 1024.0, 2),
        "hardware": {"os": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count(), "gpu_used": False},
        "memory_rss_mb": {"before": rss_before, "after": rss_after, "delta": round(rss_after - rss_before, 2) if rss_before and rss_after else None},
        "feature_engineering_latency": {"single_with_25_cycle_history": fe_single_hist, "batch_64": fe_batch64},
        "model_only_native_joblib": {
            "single_record": m_single,
            "batch_64": {**m_b64, "throughput_rec_per_sec": round(64.0 / (m_b64["median_ms"] / 1000.0), 1)},
            "batch_256": {**m_b256, "throughput_rec_per_sec": round(256.0 / (m_b256["median_ms"] / 1000.0), 1)},
        },
        "complete_pipeline_latency": {"single_with_25_cycle_history": full_single, "batch_64": full_b64},
        "end_to_end_http_api_testclient": http_single,
        "onnx_runtime_cpu": onnx_report,
    }
    out_path = Path("benchmarks/inference_benchmark_phase2_FD001.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[bench_p2] FE(25cyc)={fe_single_hist['median_ms']}ms | Model(1)={m_single['median_ms']}ms | Full(1)={full_single['median_ms']}ms | HTTP={http_single['median_ms']}ms")
    print(f"[bench_p2] ONNX available={onnx_report.get('available')} max_diff={onnx_report.get('max_abs_diff_vs_native')}")


if __name__ == "__main__":
    main()
