"""
MaintenX AI — Reproducible CPU Inference Benchmark (Native vs Batch vs Optional ONNX).

Records:
- Hardware configuration (OS, CPU count, Python version)
- Warm-up policy and number of timed iterations
- Median latency, P95 latency, throughput (samples/sec)
- Model artifact size
- Optional ONNX export & numerical equivalence verification (if onnxruntime + skl2onnx available)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np

from src.data.loader import load_cmapss_raw_table
from src.features.engineering import TabularFeaturePipeline


def _measure_latencies(fn, warmup: int = 10, runs: int = 100) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    times_ms: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "warmup_runs": warmup,
        "timed_runs": runs,
        "median_ms": round(float(np.median(arr)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def run_benchmark(subset: str = "FD001", out_dir: Path = Path("benchmarks")) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = Path("models/artifacts") / subset / "champion_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Champion metadata not found at {meta_path}. Run training first.")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model = joblib.load(meta["model_artifact_path"])
    pipeline: TabularFeaturePipeline = joblib.load(meta["pipeline_artifact_path"])

    test_df = load_cmapss_raw_table(Path("data/raw") / f"test_{subset}.txt")
    X_all, _ = pipeline.transform_dataframe(test_df, scale=True)
    X_single = X_all[:1].astype(np.float32)
    X_batch_64 = X_all[:64].astype(np.float32)
    X_batch_256 = X_all[:256].astype(np.float32)

    native_single = _measure_latencies(lambda: model.predict(X_single), warmup=15, runs=150)
    native_b64 = _measure_latencies(lambda: model.predict(X_batch_64), warmup=10, runs=100)
    native_b256 = _measure_latencies(lambda: model.predict(X_batch_256), warmup=10, runs=80)

    onnx_report: Dict = {"available": False, "reason": "skl2onnx / onnxruntime not installed on host"}
    try:
        import onnxruntime as ort  # type: ignore
        from skl2onnx import convert_sklearn  # type: ignore
        from skl2onnx.common.data_types import FloatTensorType  # type: ignore

        onnx_path = Path(meta["model_artifact_path"]).with_suffix(".onnx")
        initial_type = [("float_input", FloatTensorType([None, X_all.shape[1]]))]
        onnx_model = convert_sklearn(model, initial_types=initial_type)
        onnx_path.write_bytes(onnx_model.SerializeToString())

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name

        onnx_single = _measure_latencies(lambda: sess.run(None, {in_name: X_single}), warmup=15, runs=150)
        onnx_b64 = _measure_latencies(lambda: sess.run(None, {in_name: X_batch_64}), warmup=10, runs=100)

        p_native = np.asarray(model.predict(X_batch_256), dtype=np.float64)
        p_onnx = np.asarray(sess.run(None, {in_name: X_batch_256})[0], dtype=np.float64).ravel()
        max_abs_diff = float(np.max(np.abs(p_native - p_onnx)))

        onnx_report = {
            "available": True,
            "onnx_path": str(onnx_path.as_posix()),
            "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
            "single_record": onnx_single,
            "batch_64": onnx_b64,
            "max_abs_diff_vs_native": max_abs_diff,
            "numerical_equivalence_within_1e-3": bool(max_abs_diff <= 1e-3),
        }
    except Exception as exc:
        onnx_report = {"available": False, "reason": str(exc)}

    model_size_kb = round(Path(meta["model_artifact_path"]).stat().st_size / 1024.0, 2)
    report = {
        "subset": subset,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": meta["version"],
        "algorithm": meta["champion_model"],
        "model_size_kb": model_size_kb,
        "n_features": int(X_all.shape[1]),
        "hardware": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "gpu_used": False,
        },
        "native_joblib_cpu": {
            "single_record": native_single,
            "batch_64": {
                **native_b64,
                "throughput_samples_per_sec": round(64.0 / (native_b64["median_ms"] / 1000.0), 1),
            },
            "batch_256": {
                **native_b256,
                "throughput_samples_per_sec": round(256.0 / (native_b256["median_ms"] / 1000.0), 1),
            },
        },
        "onnx_runtime_cpu": onnx_report,
    }
    out_path = out_dir / f"inference_benchmark_{subset}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[benchmark] Saved -> {out_path}")
    print(
        f"[benchmark] Native CPU | single median={native_single['median_ms']:.3f} ms | "
        f"batch64 median={native_b64['median_ms']:.3f} ms ({report['native_joblib_cpu']['batch_64']['throughput_samples_per_sec']:.0f} rec/s)"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="FD001")
    args = parser.parse_args()
    run_benchmark(subset=args.subset)


if __name__ == "__main__":
    main()
