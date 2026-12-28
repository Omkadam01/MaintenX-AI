import React from "react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from "recharts";
import { api } from "../lib/api";

export function Explainability() {
  const [data, setData] = React.useState<any>(null);
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    api.explainability("FD001").then(setData).catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="card text-sm text-rose-400">{error}</div>;
  if (!data) return <div className="card text-sm text-slate-400">Loading explainability artifacts...</div>;

  const useShap = data.shap_available && (data.top_shap_features?.length ?? 0) > 0;
  const chartData = (useShap ? data.top_shap_features : data.top_features ?? []).slice(0, 15).map((d: any) => ({
    feature: d.feature,
    value: Number((useShap ? d.mean_abs_shap : d.importance).toFixed(4)),
  }));

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Explainable AI — Active XGBoost SHAP</h1>
        <p className="text-xs text-slate-500">
          {useShap
            ? `SHAP TreeExplainer mean |SHAP| computed directly on active model fd001-xgboost-v2.0.0 (XGBRegressor) over ${data.shap_sample_size} selection-validation samples.`
            : `Feature importance method: ${data.importance_method}`}
        </p>
      </div>

      <div className="card">
        <h2 className="mb-3 text-sm font-semibold">Top 15 Predictive Features</h2>
        <div className="h-96">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={[...chartData].reverse()} layout="vertical" margin={{ left: 90 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.3} />
              <XAxis type="number" stroke="#94a3b8" fontSize={11} />
              <YAxis type="category" dataKey="feature" stroke="#94a3b8" fontSize={11} width={130} />
              <Tooltip contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", borderRadius: 8 }} />
              <Bar dataKey="value" fill="#0d9488" radius={[0, 4, 4, 0]} name={useShap ? "Mean |SHAP|" : "Importance"} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="card text-xs space-y-1.5">
        <h2 className="text-sm font-semibold">Interpretation Limitations</h2>
        {(data.limitations ?? []).map((l: string, i: number) => (
          <p key={i} className="text-slate-500">• {l}</p>
        ))}
      </div>
    </div>
  );
}
