import React from "react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend, CartesianGrid } from "recharts";
import { api, fmtNum } from "../lib/api";

export function ModelPerformance() {
  const [data, setData] = React.useState<any>(null);
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    api
      .models()
      .then((res) => setData(res.experiment_comparison))
      .catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="card text-sm text-rose-400">{error}</div>;
  if (!data) return <div className="card text-sm text-slate-400">Loading experiment results...</div>;

  const chartData = (data.models_ranked_by_val_rmse ?? []).map((r: any) => ({
    name: r.model,
    val_rmse: Number(r.val_metrics_all.rmse.toFixed(2)),
    test_rmse: Number(r.test_metrics_last_cycle.rmse.toFixed(2)),
  }));

  const riskTest = data.failure_risk_classifier?.official_test;
  const conf = data.conformal_intervals;

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Model Performance & Evaluation ({data.subset})</h1>
        <p className="text-xs text-slate-500">
          Champion selected strictly on <strong>engine-grouped validation RMSE</strong> ({data.split_summary.n_train_engines} train / {data.split_summary.n_val_engines} val engines, {data.split_summary.engine_overlap_count} overlap). Official test ({data.split_summary.n_test_engines} engines) evaluated once at the end.
        </p>
      </div>

      <div className="card">
        <h2 className="mb-3 text-sm font-semibold">Validation vs Official Held-Out Test RMSE (cycles, lower is better)</h2>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.3} />
              <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
              <YAxis stroke="#94a3b8" fontSize={11} />
              <Tooltip contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", borderRadius: 8 }} />
              <Legend />
              <Bar dataKey="val_rmse" name="Val RMSE (all cycles)" fill="#0f766e" radius={[4, 4, 0, 0]} />
              <Bar dataKey="test_rmse" name="Official Test RMSE (last cycle)" fill="#64748b" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="card overflow-x-auto">
        <h2 className="mb-3 text-sm font-semibold">Experiment Leaderboard (Ranked by Validation RMSE)</h2>
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
            <tr>
              <th className="py-2 pr-3">Model</th>
              <th className="py-2 pr-3">Val RMSE</th>
              <th className="py-2 pr-3">Val MAE</th>
              <th className="py-2 pr-3">Val R²</th>
              <th className="py-2 pr-3">Test RMSE (cap)</th>
              <th className="py-2 pr-3">Test MAE</th>
              <th className="py-2 pr-3">Test NASA Score</th>
              <th className="py-2 pr-3">Size (KB)</th>
              <th className="py-2">Train (s)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
            {(data.models_ranked_by_val_rmse ?? []).map((r: any, i: number) => (
              <tr key={r.model} className={i === 0 ? "bg-tealx-700/10 font-medium" : ""}>
                <td className="py-2 pr-3">{r.model} {i === 0 && <span className="badge-healthy ml-1">Champion</span>}</td>
                <td className="py-2 pr-3">{fmtNum(r.val_metrics_all.rmse)}</td>
                <td className="py-2 pr-3">{fmtNum(r.val_metrics_all.mae)}</td>
                <td className="py-2 pr-3">{fmtNum(r.val_metrics_all.r2, 3)}</td>
                <td className="py-2 pr-3">{fmtNum(r.test_metrics_last_cycle.rmse)}</td>
                <td className="py-2 pr-3">{fmtNum(r.test_metrics_last_cycle.mae)}</td>
                <td className="py-2 pr-3">{fmtNum(r.test_metrics_last_cycle.nasa_score, 1)}</td>
                <td className="py-2 pr-3">{fmtNum(r.model_size_kb, 1)}</td>
                <td className="py-2">{fmtNum(r.train_seconds, 2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="card text-xs space-y-2">
          <h2 className="text-sm font-semibold">Task B: Failure-Risk Classifier (Official Test)</h2>
          <p className="text-slate-500">Horizon: ≤ {data.failure_risk_classifier?.horizon_cycles} cycles | Val-selected threshold: {fmtNum(data.failure_risk_classifier?.threshold_selected_on_val, 2)}</p>
          <div className="grid grid-cols-2 gap-2 pt-1">
            <div>Precision: <strong>{fmtNum(riskTest?.precision, 3)}</strong></div>
            <div>Recall: <strong>{fmtNum(riskTest?.recall, 3)}</strong></div>
            <div>F1 Score: <strong>{fmtNum(riskTest?.f1, 3)}</strong></div>
            <div>ROC-AUC: <strong>{fmtNum(riskTest?.roc_auc, 3)}</strong></div>
            <div>PR-AUC: <strong>{fmtNum(riskTest?.pr_auc, 3)}</strong></div>
            <div>False-Alert Rate: <strong>{fmtNum(riskTest?.false_alert_rate, 3)}</strong></div>
          </div>
        </div>

        <div className="card text-xs space-y-2">
          <h2 className="text-sm font-semibold">Task C: Split-Conformal Intervals</h2>
          <p className="text-slate-500">Nominal coverage: {((conf?.nominal_coverage ?? 0.9) * 100).toFixed(0)}% | Calibrated half-width: ±{fmtNum(conf?.half_width_cycles, 1)} cycles</p>
          <div className="grid grid-cols-2 gap-2 pt-1">
            <div>Val Coverage: <strong>{fmtNum((conf?.validation?.empirical_coverage ?? 0) * 100, 1)}%</strong></div>
            <div>Test Coverage: <strong>{fmtNum((conf?.official_test_capped?.empirical_coverage ?? 0) * 100, 1)}%</strong></div>
            <div>Test Mean Width: <strong>{fmtNum(conf?.official_test_capped?.mean_interval_width_cycles, 1)} cyc</strong></div>
          </div>
          <p className="text-[11px] text-slate-500 pt-1">Coverage guarantees require exchangeability; temporal correlation and shift can reduce empirical coverage.</p>
        </div>
      </div>
    </div>
  );
}
