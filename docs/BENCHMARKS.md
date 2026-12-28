# Inference Benchmark Results

Source artifact: `benchmarks/inference_benchmark_FD001.json`

## Environment

- **OS:** Windows 11 (10.0.26300)
- **CPU:** Intel Core i5-8350U (8 logical threads), **GPU used:** `false`
- **Python:** 3.13.0
- **Model:** `fd001-mlp_neural-v1.0.0` (`MLPRegressor`, 153 features, **244.44 KB**)

## Native `joblib` CPU Measurements

| Mode | Warm-up | Timed Runs | Median Latency | Mean Latency | P95 Latency | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| Single record (`batch=1`) | 15 | 150 | **0.1241 ms** | 0.1398 ms | **0.2217 ms** | — |
| Batch (`batch=64`) | 10 | 100 | **0.2739 ms** | 0.3146 ms | **0.5849 ms** | **233,661.9 rec/s** |
| Batch (`batch=256`) | 10 | 80 | **0.7227 ms** | 0.8709 ms | **1.4254 ms** | **354,227.2 rec/s** |

## ONNX Runtime Status

- `available: false` — `onnxruntime` and `skl2onnx` are not installed on the local Python 3.13 host.
- `benchmarks/benchmark_inference.py` automatically runs ONNX export, latency benchmarking, and numerical equivalence verification (`max_abs_diff <= 1e-3`) once `skl2onnx` and `onnxruntime` are installed.
