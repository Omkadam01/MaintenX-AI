import React from "react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from "recharts";
import { AlertCircle, CheckCircle2, Cpu, ShieldAlert } from "lucide-react";
import { api, fmtNum, healthBadgeClass } from "../lib/api";

export function FleetOverview({ onSelectAsset }: { onSelectAsset: (assetId: string) => void }) {
  const [data, setData] = React.useState<any>(null);
  const [alerts, setAlerts] = React.useState<any[]>([]);
  const [filter, setFilter] = React.useState<string>("all");
  const [search, setSearch] = React.useState<string>("");
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    Promise.all([api.assets(), api.alerts("open")])
      .then(([a, al]) => {
        setData(a);
        setAlerts(al.alerts ?? []);
      })
      .catch((e) => setError(e.message));
  }, []);

  if (error) {
    return <div className="card border-rose-500/40 text-sm text-rose-400">Failed to load fleet overview: {error}</div>;
  }
  if (!data) {
    return <div className="card text-sm text-slate-400">Loading fleet condition data from backend...</div>;
  }

  const s = data.summary ?? {};
  const chartData = [
    { name: "Healthy", count: s.healthy ?? 0, color: "#10b981" },
    { name: "Warning", count: s.warning ?? 0, color: "#f59e0b" },
    { name: "Critical", count: s.critical ?? 0, color: "#f43f5e" },
    { name: "Unknown", count: s.unknown ?? 0, color: "#64748b" },
  ];

  const assets = (data.assets ?? []).filter((a: any) => {
    if (filter !== "all" && a.health_status !== filter) return false;
    if (search && !a.asset_id.toLowerCase().includes(search.toLowerCase())) return false;
    return true;
  });

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold text-slate-900 dark:text-white">Fleet Overview</h1>
          <p className="text-xs text-slate-500 dark:text-slate-400">{data.data_label}</p>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="card">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Total Assets</span>
            <Cpu className="h-4 w-4 text-tealx-600" />
          </div>
          <div className="mt-2 text-2xl font-semibold">{s.total ?? 0}</div>
        </div>
        <div className="card">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Healthy</span>
            <CheckCircle2 className="h-4 w-4 text-emerald-500" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-emerald-600 dark:text-emerald-400">{s.healthy ?? 0}</div>
        </div>
        <div className="card">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Warning / Review</span>
            <AlertCircle className="h-4 w-4 text-amber-500" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-amber-600 dark:text-amber-400">{s.warning ?? 0}</div>
        </div>
        <div className="card">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Critical ({alerts.length} open alerts)</span>
            <ShieldAlert className="h-4 w-4 text-rose-500" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-rose-600 dark:text-rose-400">{s.critical ?? 0}</div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="card lg:col-span-2">
          <h2 className="mb-3 text-sm font-semibold">Fleet Health Distribution</h2>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", borderRadius: 8 }} />
                <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                  {chartData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <h2 className="mb-3 text-sm font-semibold">Open High-Priority Alerts</h2>
          <div className="max-h-56 space-y-2 overflow-y-auto">
            {alerts.length === 0 ? (
              <p className="text-xs text-slate-500">No open alerts.</p>
            ) : (
              alerts.slice(0, 8).map((al) => (
                <div key={al.id} className="rounded-lg border border-slate-200 p-2.5 text-xs dark:border-slate-800">
                  <div className="flex items-center justify-between">
                    <button
                      className="font-semibold text-tealx-600 hover:underline dark:text-tealx-500"
                      onClick={() => onSelectAsset(al.asset_id)}
                    >
                      {al.asset_id}
                    </button>
                    <span className={healthBadgeClass(al.severity)}>{al.severity}</span>
                  </div>
                  <p className="mt-1 text-slate-600 dark:text-slate-300">
                    Est. RUL: {fmtNum(al.predicted_rul, 1)} cycles
                  </p>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      <div className="card">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold">Monitored Engines ({assets.length})</h2>
          <div className="flex items-center gap-2">
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search asset ID..."
              className="rounded-lg border border-slate-300 bg-transparent px-2.5 py-1.5 text-xs dark:border-slate-700"
            />
            <select
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-navy-800"
            >
              <option value="all">All Status</option>
              <option value="critical">Critical</option>
              <option value="warning">Warning</option>
              <option value="healthy">Healthy</option>
            </select>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
              <tr>
                <th className="py-2 pr-3">Asset ID</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2 pr-3">Latest Cycle</th>
                <th className="py-2 pr-3">Est. RUL (cycles)</th>
                <th className="py-2 pr-3">Conformal Range</th>
                <th className="py-2 pr-3">Risk Score</th>
                <th className="py-2">Model Version</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
              {assets.slice(0, 40).map((a: any) => (
                <tr key={a.asset_id} className="hover:bg-slate-50 dark:hover:bg-navy-800/50">
                  <td className="py-2 pr-3">
                    <button
                      onClick={() => onSelectAsset(a.asset_id)}
                      className="font-medium text-tealx-700 hover:underline dark:text-tealx-500"
                    >
                      {a.asset_id}
                    </button>
                  </td>
                  <td className="py-2 pr-3">
                    <span className={healthBadgeClass(a.health_status)}>{a.health_status}</span>
                  </td>
                  <td className="py-2 pr-3">{a.latest_cycle}</td>
                  <td className="py-2 pr-3 font-medium">{fmtNum(a.latest_rul_pred, 1)}</td>
                  <td className="py-2 pr-3 text-slate-500">
                    {a.conformal_lower != null ? `[${fmtNum(a.conformal_lower, 1)}, ${fmtNum(a.conformal_upper, 1)}]` : "—"}
                  </td>
                  <td className="py-2 pr-3">{a.latest_risk_score != null ? `${(a.latest_risk_score * 100).toFixed(1)}%` : "—"}</td>
                  <td className="py-2 text-slate-500">{a.model_version ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
