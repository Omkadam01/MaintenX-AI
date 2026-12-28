import React from "react";
import { api, fmtNum, healthBadgeClass } from "../lib/api";

export function PredictiveMaintenance() {
  const [unitNr, setUnitNr] = React.useState(1);
  const [result, setResult] = React.useState<any>(null);
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  const runPrediction = async () => {
    setLoading(true);
    setError(null);
    try {
      const traj = await api.replayEngine(unitNr, "FD001", false);
      const obs = traj.observations;
      const last = obs[obs.length - 1];
      const history = obs.slice(Math.max(0, obs.length - 25), obs.length - 1);
      const pred = await api.predictRul({ observation: last, history, source: "predictive_ui" });
      setResult(pred);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Predictive Maintenance Inference</h1>
        <p className="text-xs text-slate-500">
          Executes live inference via <code className="text-tealx-500">POST /api/v1/predict/rul</code> using causal sensor history from NASA C-MAPSS test engines.
        </p>
      </div>

      <div className="card flex flex-wrap items-end gap-3">
        <div>
          <label className="mb-1 block text-xs text-slate-500">Select Test Engine Unit (1–100)</label>
          <input
            type="number"
            min={1}
            max={100}
            value={unitNr}
            onChange={(e) => setUnitNr(Number(e.target.value))}
            className="w-32 rounded-lg border border-slate-300 bg-transparent px-3 py-2 text-sm dark:border-slate-700"
          />
        </div>
        <button className="btn-primary" onClick={runPrediction} disabled={loading}>
          {loading ? "Running Inference..." : "Run RUL & Risk Prediction"}
        </button>
      </div>

      {error && <div className="card border-rose-500/40 text-sm text-rose-400">{error}</div>}

      {result && (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="card space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold">Engine FD001-E{String(result.unit_nr).padStart(3, "0")} @ Cycle {result.cycle}</h2>
              <span className={healthBadgeClass(result.health_status)}>{result.health_status}</span>
            </div>
            <div className="text-4xl font-bold text-tealx-600 dark:text-tealx-500">
              {fmtNum(result.predicted_rul_cycles, 1)} <span className="text-base font-normal text-slate-500">cycles</span>
            </div>
            <p className="text-xs text-slate-500">
              Split-conformal interval ({(result.conformal_nominal_coverage * 100).toFixed(0)}% nominal):{" "}
              <strong>
                [{fmtNum(result.conformal_lower_cycles, 1)}, {fmtNum(result.conformal_upper_cycles, 1)}] cycles
              </strong>
            </p>
            <div className="rounded-lg bg-slate-100 p-3 text-xs dark:bg-navy-800">
              <strong>Maintenance Recommendation:</strong> {result.recommendation}
            </div>
          </div>

          <div className="card space-y-2 text-xs">
            <h2 className="text-sm font-semibold">Failure-Risk & Provenance</h2>
            <div className="flex justify-between border-b border-slate-200 py-1.5 dark:border-slate-800">
              <span className="text-slate-500">Risk Score (≤ {result.failure_risk_horizon_cycles} cyc horizon)</span>
              <span className="font-semibold">
                {result.failure_risk_score != null ? `${(result.failure_risk_score * 100).toFixed(1)}%` : "—"}
              </span>
            </div>
            <div className="flex justify-between border-b border-slate-200 py-1.5 dark:border-slate-800">
              <span className="text-slate-500">Risk Alert Triggered</span>
              <span className={result.failure_risk_alert ? "text-rose-400 font-semibold" : "text-emerald-400 font-semibold"}>
                {result.failure_risk_alert ? "YES — REVIEW" : "NO"}
              </span>
            </div>
            <div className="flex justify-between border-b border-slate-200 py-1.5 dark:border-slate-800">
              <span className="text-slate-500">Model Version</span>
              <span className="font-mono">{result.model_version}</span>
            </div>
            <div className="flex justify-between border-b border-slate-200 py-1.5 dark:border-slate-800">
              <span className="text-slate-500">Batch Inference Latency</span>
              <span>{fmtNum(result.batch_inference_ms, 2)} ms</span>
            </div>
            <p className="pt-1 text-[11px] text-slate-500">{result.risk_score_note}</p>
          </div>
        </div>
      )}
    </div>
  );
}
