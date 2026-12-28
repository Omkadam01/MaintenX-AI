import React from "react";
import { api, fmtNum, healthBadgeClass } from "../lib/api";

export function MonitoringDrift() {
  const [data, setData] = React.useState<any>(null);
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    api.monitoring().then(setData).catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="card text-sm text-rose-400">{error}</div>;
  if (!data) return <div className="card text-sm text-slate-400">Loading monitoring telemetry...</div>;

  const unsh = data.drift_verification_report?.unshifted_validation_check;
  const shift = data.drift_verification_report?.intentionally_shifted_scenario;
  const bench = data.inference_benchmark;

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Monitoring, Drift Detection & Benchmarks</h1>
        <p className="text-xs text-slate-500">{data.distinction_note}</p>
      </div>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <div className="card">
          <div className="text-xs text-slate-500">Predictions Logged</div>
          <div className="mt-1 text-2xl font-semibold">{data.total_predictions_logged}</div>
        </div>
        <div className="card">
          <div className="text-xs text-slate-500">Median API Latency</div>
          <div className="mt-1 text-2xl font-semibold">{fmtNum(data.recent_latency_ms?.median, 2)} ms</div>
        </div>
        <div className="card">
          <div className="text-xs text-slate-500">P95 API Latency</div>
          <div className="mt-1 text-2xl font-semibold">{fmtNum(data.recent_latency_ms?.p95, 2)} ms</div>
        </div>
        <div className="card">
          <div className="text-xs text-slate-500">Mean Predicted RUL</div>
          <div className="mt-1 text-2xl font-semibold">{fmtNum(data.prediction_distribution_recent?.mean_rul, 1)} cyc</div>
        </div>
      </div>

      {bench && (
        <div className="card text-xs space-y-2">
          <h2 className="text-sm font-semibold">CPU Inference Benchmark ({bench.algorithm})</h2>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <div>Single Median: <strong>{fmtNum(bench.native_joblib_cpu?.single_record?.median_ms, 3)} ms</strong></div>
            <div>Single P95: <strong>{fmtNum(bench.native_joblib_cpu?.single_record?.p95_ms, 3)} ms</strong></div>
            <div>Batch-64 Throughput: <strong>{fmtNum(bench.native_joblib_cpu?.batch_64?.throughput_samples_per_sec, 0)} rec/s</strong></div>
            <div>Model Size: <strong>{fmtNum(bench.model_size_kb, 1)} KB</strong></div>
          </div>
          <p className="text-slate-500">
            ONNX Runtime status: {bench.onnx_runtime_cpu?.available ? `Available (max abs diff=${bench.onnx_runtime_cpu.max_abs_diff_vs_native})` : `Unavailable (${bench.onnx_runtime_cpu?.reason})`}
          </p>
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {unsh && (
          <div className="card text-xs">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="text-sm font-semibold">Unshifted Validation Sample</h2>
              <span className={unsh.overall_status === "stable" ? "badge-healthy" : "badge-warning"}>{unsh.overall_status}</span>
            </div>
            <p className="mb-2 text-slate-500">Evaluated: {unsh.features_evaluated} | Warning: {unsh.features_warning} | Critical: {unsh.features_critical}</p>
            <div className="max-h-56 overflow-y-auto space-y-1">
              {(unsh.features ?? []).slice(0, 8).map((f: any) => (
                <div key={f.feature} className="flex justify-between border-b border-slate-100 py-1 dark:border-slate-800/70">
                  <span>{f.feature}</span>
                  <span>PSI={fmtNum(f.psi, 3)} | shift={fmtNum(f.mean_shift_sigma, 2)}σ</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {shift && (
          <div className="card text-xs">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="text-sm font-semibold">Synthetic Drift Verification Test</h2>
              <span className={healthBadgeClass(shift.overall_status === "critical_drift" ? "critical" : "warning")}>{shift.overall_status}</span>
            </div>
            <p className="mb-2 text-amber-500">{shift.label}</p>
            <div className="max-h-56 overflow-y-auto space-y-1">
              {(shift.features ?? []).slice(0, 8).map((f: any) => (
                <div key={f.feature} className="flex justify-between border-b border-slate-100 py-1 dark:border-slate-800/70">
                  <span className={f.status === "critical_drift" ? "font-semibold text-rose-400" : ""}>{f.feature}</span>
                  <span>PSI={fmtNum(f.psi, 3)} | shift={fmtNum(f.mean_shift_sigma, 2)}σ</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
