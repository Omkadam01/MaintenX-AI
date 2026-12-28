"""Phase 4 fresh performance benchmark (post-fast-NumPy-serving switch)."""
from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
from fastapi.testclient import TestClient

from backend.app.main import app
from src.data.loader import load_cmapss_raw_table


def main() -> None:
    rss0 = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    df = load_cmapss_raw_table(Path("data/raw/test_FD001.txt"))
    u1 = df[df["unit_nr"] == 1].head(25).to_dict(orient="records")
    payload = {"observation": u1[-1], "history": u1[:-1], "source": "phase4_bench"}

    t_start = time.perf_counter()
    with TestClient(app) as client:
        cold_start_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        # Warm-up
        for _ in range(5):
            r = client.post("/api/v1/predict/rul", json=payload)
            assert r.status_code == 200

        latencies = []
        server_infer_ms = []
        for _ in range(40):
            t0 = time.perf_counter()
            r = client.post("/api/v1/predict/rul", json=payload)
            assert r.status_code == 200
            latencies.append((time.perf_counter() - t0) * 1000.0)
            server_infer_ms.append(r.json()["batch_inference_ms"])

        # Asset list response size
        ra = client.get("/api/v1/assets")
        assets_bytes = len(ra.content)

    rss1 = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    la = np.asarray(latencies)
    sa = np.asarray(server_infer_ms)

    dist_js = list(Path("frontend/dist/assets").glob("*.js"))
    dist_css = list(Path("frontend/dist/assets").glob("*.css"))
    report = {
        "phase": "phase4_performance_report",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "active_model": "fd001-xgboost-v2.0.0",
        "serving_feature_engine": "src/features/engineering_fast.py (shift-centered vectorized NumPy)",
        "hardware": {"os": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count(), "gpu_used": False},
        "cold_start_init_ms": cold_start_ms,
        "memory_rss_mb": {"before": rss0, "after": rss1, "delta": round(rss1 - rss0, 2)},
        "http_predict_rul_single_25cyc_hist": {
            "warmup_runs": 5,
            "timed_runs": 40,
            "median_ms": round(float(np.median(la)), 2),
            "mean_ms": round(float(np.mean(la)), 2),
            "p95_ms": round(float(np.percentile(la, 95)), 2),
            "previous_phase2_pandas_approx_ms": "190-300 ms",
        },
        "server_reported_inference_ms": {
            "median_ms": round(float(np.median(sa)), 2),
            "p95_ms": round(float(np.percentile(sa, 95)), 2),
        },
        "assets_api_response_bytes": assets_bytes,
        "frontend_bundle_bytes": {
            "js_total": sum(p.stat().st_size for p in dist_js),
            "css_total": sum(p.stat().st_size for p in dist_css),
        },
    }
    out = Path("benchmarks/phase4_performance_report.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
