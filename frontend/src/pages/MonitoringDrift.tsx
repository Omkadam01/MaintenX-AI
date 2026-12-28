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

  const p4 = data.phase4_benchmark_local;
  const p3 = data.phase3_xgb_benchmark_local;
  const histMlp = data.historical_mlp_benchmark_local;
  const driftCal = data.drift_calibration_report;

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Monitoring, Drift & Performance Benchmarks</h1>
        <p className="text-xs text-slate-500">{data.distinction_note}</p>
      </div>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <div className="card">
          <div className="text-xs text-slate-500">Active Serving Model</div>
          <div className="mt-1 font-mono text-sm font-semibold text-tealx-500">{data.active_model_version ?? "—"}</div>
        </div>
        <div className="card">
          <div className="text-xs text-slate-500">Runtime Predictions Logged</div>
          <div className="mt-1 text-2xl font-semibold">{data.total_predictions_logged}</div>
        </div>
        <div className="card">
          <div className="text-xs text-slate-500">Observed Runtime Median</div>
          <div className="mt-1 text-2xl font-semibold">{fmtNum(data.recent_latency_ms?.median, 1)} ms</div>
          <div className="text-[10px] text-slate-500">n={data.recent_latency_ms?.sample_count ?? 0} live requests</div>
        </div>
        <div className="card">
          <div className="text-xs text-slate-500">Mean Predicted RUL</div>
          <div className="mt-1 text-2xl font-semibold">{fmtNum(data.prediction_distribution_recent?.mean_rul, 1)} cyc</div>
        </div>
      </div>

      <p className="text-[11px] text-slate-500">{data.recent_latency_ms?.note}</p>

      {p4 && (
        <div className="card text-xs space-y-2 border-tealx-600/40">
          <h2 className="text-sm font-semibold">Local Hardware Benchmark — Active XGBoost + Vectorized NumPy FE</h2>
          <p className="text-slate-500">Measured locally on Windows CPU (NOT cloud Render latency) · 5 warmup / 40 timed HTTP requests.</p>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4 pt-1">
            <div>HTTP Median (25-cyc hist): <strong>{fmtNum(p4.http_predict_rul_single_25cyc_hist?.median_ms, 2)} ms</strong></div>
            <div>HTTP P95: <strong>{fmtNum(p4.http_predict_rul_single_25cyc_hist?.p95_ms, 2)} ms</strong></div>
            <div>XGB Model Size: <strong>{fmtNum(p3?.phase2_xgboost_champion?.model_size_kb, 1)} KB</strong></div>
            <div>RSS Memory: <strong>{fmtNum(p4.memory_rss_mb?.after, 1)} MB</strong></div>
          </div>
          {p3?.feature_engineering_optimization && (
            <p className="text-slate-500">
              FE Speedup (NumPy vs pandas, 25-cyc hist): <strong>{p3.feature_engineering_optimization.single_with_25cyc_hist.speedup_median_x}× faster</strong> (`max |diff| = {p3.feature_engineering_optimization.max_abs_diff_vs_pandas_full_test.toExponential(2)}`, causal diff = 0).
            </p>
          )}
        </div>
      )}

      {driftCal && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="card text-xs space-y-2">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold">Calibrated Drift — Natural Validation Folds</h2>
              <span className="badge-healthy">{driftCal.natural_critical_false_alert_rate * 100}% crit false alerts</span>
            </div>
            <p className="text-slate-500">Thresholds: KS α={driftCal.calibrated_thresholds.ks_alpha_bonferroni_style}, PSI warn={driftCal.calibrated_thresholds.psi_warning}, crit={driftCal.calibrated_thresholds.psi_critical}.</p>
            <div className="space-y-1">
              {(driftCal.natural_unshifted_folds ?? []).map((f: any) => (
                <div key={f.seed} className="flex justify-between border-b border-slate-100 py-1 dark:border-slate-800/70">
                  <span>Validation Fold (seed={f.seed})</span>
                  <span>{f.overall_status} (warn={f.warn}, crit={f.crit})</span>
                </div>
              ))}
            </div>
          </div>

          <div className="card text-xs space-y-2">
            <h2 className="text-sm font-semibold">Simulated Drift Tests (Synthetic Injections)</h2>
            <p className="text-amber-500">Synthetic perturbation tests verifying detector sensitivity — NOT live production incidents.</p>
            <div className="space-y-1">
              {Object.entries(driftCal.shifted_scenarios ?? {}).map(([k, v]: [string, any]) => (
                <div key={k} className="flex justify-between border-b border-slate-100 py-1 dark:border-slate-800/70">
                  <span className="font-mono">{k}</span>
                  <span className={healthBadgeClass(v.overall_status === "critical_drift" ? "critical" : "warning")}>{v.overall_status} (crit={v.crit})</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {histMlp && (
        <div className="card text-xs text-slate-500">
          <strong className="text-slate-300">Historical Phase 1 MLP Reference (Local CPU, Not Active Model):</strong>{" "}
          `mlp_neural` (`{fmtNum(histMlp.model_size_kb, 1)} KB`): single native median {fmtNum(histMlp.native_joblib_cpu?.single_record?.median_ms, 3)} ms. Separate from active XGBoost benchmarks above.
        </div>
      )}
    </div>
  );
}
