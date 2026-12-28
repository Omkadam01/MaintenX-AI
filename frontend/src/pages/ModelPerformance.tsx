import React from "react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend, CartesianGrid } from "recharts";
import { api, fmtNum } from "../lib/api";

export function ModelPerformance() {
  const [payload, setPayload] = React.useState<any>(null);
  const [showHistorical, setShowHistorical] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    api.models().then(setPayload).catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="card text-sm text-rose-400">{error}</div>;
  if (!payload) return <div className="card text-sm text-slate-400">Loading verified model evaluations...</div>;

  const p2 = payload.phase2_experiment;
  const tmp = payload.temporal_results;
  const p1 = payload.experiment_comparison;

  const gru = tmp?.results?.find((r: any) => r.model === "gru_seq");
  const cnn = tmp?.results?.find((r: any) => r.model === "cnn1d_seq");
  const xgbRow = p2?.models_ranked_by_sel_val_obs_rmse?.find((r: any) => r.model === "xgboost");

  // Combined 3-way 70/15/15 split comparison (all 8 models evaluated on identical split!)
  const combinedRows: any[] = [];
  if (gru) {
    combinedRows.push({
      model: "gru_seq (Kaggle T4 GPU)",
      badge: "Offline Leader",
      sel_val: gru.val_metrics_obs.rmse,
      cal: gru.cal_metrics_obs.rmse,
      test_cap: gru.test_metrics_last_cycle_capped.rmse,
      test_unc: gru.test_metrics_last_cycle_uncapped.rmse,
    });
  }
  for (const r of p2?.models_ranked_by_sel_val_obs_rmse ?? []) {
    combinedRows.push({
      model: r.model,
      badge: r.model === "xgboost" ? "Active Served" : null,
      sel_val: r.sel_val_per_obs_capped.rmse,
      cal: r.cal_per_obs_capped.rmse,
      test_cap: r.test_last_cycle_capped.rmse,
      test_unc: r.test_last_cycle_uncapped.rmse,
    });
  }
  if (cnn) {
    combinedRows.push({
      model: "cnn1d_seq (Kaggle T4 GPU)",
      badge: "Offline",
      sel_val: cnn.val_metrics_obs.rmse,
      cal: cnn.cal_metrics_obs.rmse,
      test_cap: cnn.test_metrics_last_cycle_capped.rmse,
      test_unc: cnn.test_metrics_last_cycle_uncapped.rmse,
    });
  }
  combinedRows.sort((a, b) => a.sel_val - b.sel_val);

  const chartData = combinedRows.map((r) => ({
    name: r.model.replace(" (Kaggle T4 GPU)", "*"),
    sel_val: Number(r.sel_val.toFixed(2)),
    test_cap: Number(r.test_cap.toFixed(2)),
  }));

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Model Performance & Evaluation (FD001)</h1>
        <p className="text-xs text-slate-500">
          All 8 models below were evaluated on the identical <strong>engine-grouped 3-way split (70 train / 15 sel-val / 15 cal, 0 overlap)</strong>.
        </p>
      </div>

      <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-2 text-xs text-amber-800 dark:text-amber-200">
        <strong>Historical Test Reuse Disclosure:</strong> {payload.test_reuse_disclosure}
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="card border-tealx-600/50 space-y-1.5 text-xs">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">Active Deployed Model — XGBoost</h2>
            <span className="badge-healthy">SERVING LIVE</span>
          </div>
          <div className="font-mono text-tealx-600 dark:text-tealx-500">{payload.active_version}</div>
          <div className="grid grid-cols-2 gap-2 pt-1">
            <div>Sel-Val RMSE: <strong>{fmtNum(xgbRow?.sel_val_per_obs_capped?.rmse)} cyc</strong></div>
            <div>Cal RMSE: <strong>{fmtNum(xgbRow?.cal_per_obs_capped?.rmse)} cyc</strong></div>
            <div>Historical Test (cap): <strong>{fmtNum(xgbRow?.test_last_cycle_capped?.rmse)} cyc</strong></div>
            <div>Historical Test (uncap): <strong>{fmtNum(xgbRow?.test_last_cycle_uncapped?.rmse)} cyc</strong></div>
          </div>
          <p className="text-[11px] text-slate-500">Engine-grouped 70/15/15 split · Independent conformal: ±{fmtNum(p2?.independent_conformal_calibration?.half_width_cycles)} cycles.</p>
        </div>

        <div className="card space-y-1.5 text-xs">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">Offline Research Leader — GRU</h2>
            <span className="badge-neutral">NOT DEPLOYED</span>
          </div>
          <div className="font-mono text-slate-500">gru_seq_fd001.pt (Kaggle T4 GPU)</div>
          <div className="grid grid-cols-2 gap-2 pt-1">
            <div>Sel-Val RMSE: <strong>{fmtNum(gru?.val_metrics_obs?.rmse)} cyc</strong></div>
            <div>Cal RMSE: <strong>{fmtNum(gru?.cal_metrics_obs?.rmse)} cyc</strong></div>
            <div>Historical Test (cap): <strong>{fmtNum(gru?.test_metrics_last_cycle_capped?.rmse)} cyc</strong></div>
            <div>Historical Test (uncap): <strong>{fmtNum(gru?.test_metrics_last_cycle_uncapped?.rmse)} cyc</strong></div>
          </div>
          <p className="text-[11px] text-slate-500">Trained offline on Kaggle T4 GPU (21.2s). Kept out of lightweight CPU serving runtime to avoid PyTorch container bloat.</p>
        </div>
      </div>

      <div className="card">
        <h2 className="mb-2 text-sm font-semibold">3-Way Split Leaderboard: Selection-Val vs Historical Test RMSE (lower is better)</h2>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.3} />
              <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
              <YAxis stroke="#94a3b8" fontSize={11} />
              <Tooltip contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", borderRadius: 8 }} />
              <Legend />
              <Bar dataKey="sel_val" name="Sel-Val RMSE (obs, cap 125)" fill="#0f766e" radius={[4, 4, 0, 0]} />
              <Bar dataKey="test_cap" name="Historical Test RMSE (eng, cap 125)" fill="#64748b" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="card overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
            <tr>
              <th className="py-2 pr-3">Model (70/15/15 Split)</th>
              <th className="py-2 pr-3">Sel-Val RMSE</th>
              <th className="py-2 pr-3">Cal RMSE</th>
              <th className="py-2 pr-3">Test RMSE (cap)</th>
              <th className="py-2">Test RMSE (uncap)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
            {combinedRows.map((r) => (
              <tr key={r.model} className={r.badge === "Active Served" ? "bg-tealx-700/10 font-medium" : ""}>
                <td className="py-2 pr-3">
                  {r.model}
                  {r.badge === "Active Served" && <span className="badge-healthy ml-2">Active</span>}
                  {r.badge === "Offline Leader" && <span className="badge-warning ml-2">Offline Leader</span>}
                </td>
                <td className="py-2 pr-3">{fmtNum(r.sel_val)}</td>
                <td className="py-2 pr-3">{fmtNum(r.cal)}</td>
                <td className="py-2 pr-3">{fmtNum(r.test_cap)}</td>
                <td className="py-2">{fmtNum(r.test_unc)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {p1 && (
        <div className="card text-xs">
          <button className="font-semibold text-tealx-600 hover:underline dark:text-tealx-500" onClick={() => setShowHistorical((s) => !s)}>
            {showHistorical ? "Hide" : "Show"} Historical Phase 1 Experiments (80/20 Split — Different Protocol, Not Directly Comparable)
          </button>
          {showHistorical && (
            <div className="mt-3 overflow-x-auto">
              <p className="mb-2 text-slate-500">Historical Phase 1 used an 80/20 split where validation & conformal calibration shared the same 20 engines. Kept solely for provenance.</p>
              <table className="w-full text-left">
                <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                  <tr>
                    <th className="py-1.5 pr-3">Model</th>
                    <th className="py-1.5 pr-3">Val RMSE (80/20)</th>
                    <th className="py-1.5 pr-3">Test RMSE (cap)</th>
                    <th className="py-1.5">Test NASA</th>
                  </tr>
                </thead>
                <tbody>
                  {(p1.models_ranked_by_val_rmse ?? []).map((r: any) => (
                    <tr key={r.model} className="border-b border-slate-100 dark:border-slate-800/60">
                      <td className="py-1.5 pr-3">{r.model}</td>
                      <td className="py-1.5 pr-3">{fmtNum(r.val_metrics_all.rmse)}</td>
                      <td className="py-1.5 pr-3">{fmtNum(r.test_metrics_last_cycle.rmse)}</td>
                      <td className="py-1.5">{fmtNum(r.test_metrics_last_cycle.nasa_score, 1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
