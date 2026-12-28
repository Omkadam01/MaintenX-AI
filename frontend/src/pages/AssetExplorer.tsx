import React from "react";
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from "recharts";
import { api, fmtNum, healthBadgeClass } from "../lib/api";

const SENSORS = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_12", "sensor_14", "sensor_15", "sensor_20", "sensor_21"];

export function AssetExplorer({ initialAssetId }: { initialAssetId: string }) {
  const [assetId, setAssetId] = React.useState(initialAssetId || "FD001-E001");
  const [sensor, setSensor] = React.useState("sensor_4");
  const [detail, setDetail] = React.useState<any>(null);
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    if (initialAssetId) setAssetId(initialAssetId);
  }, [initialAssetId]);

  React.useEffect(() => {
    setError(null);
    api
      .assetDetail(assetId)
      .then(setDetail)
      .catch((e) => setError(e.message));
  }, [assetId]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Asset Explorer</h1>
          <p className="text-xs text-slate-500">Historical sensor telemetry and latest model-estimated RUL</p>
        </div>
        <div className="flex items-center gap-2">
          <input
            value={assetId}
            onChange={(e) => setAssetId(e.target.value.toUpperCase())}
            className="rounded-lg border border-slate-300 bg-transparent px-3 py-1.5 text-sm dark:border-slate-700"
            placeholder="FD001-E001"
          />
          <select
            value={sensor}
            onChange={(e) => setSensor(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm dark:border-slate-700 dark:bg-navy-800"
          >
            {SENSORS.map((s) => (
              <option key={s} value={s}>
                {s} {detail?.sensor_metadata?.[s]?.symbol ? `(${detail.sensor_metadata[s].symbol})` : ""}
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && <div className="card border-rose-500/40 text-sm text-rose-400">{error}</div>}
      {detail && (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <div className="card">
              <div className="text-xs text-slate-500">Asset / Status</div>
              <div className="mt-1 flex items-center gap-2">
                <span className="font-semibold">{detail.asset.asset_id}</span>
                <span className={healthBadgeClass(detail.asset.health_status)}>{detail.asset.health_status}</span>
              </div>
            </div>
            <div className="card">
              <div className="text-xs text-slate-500">Latest Cycle</div>
              <div className="mt-1 text-xl font-semibold">{detail.asset.latest_cycle}</div>
            </div>
            <div className="card">
              <div className="text-xs text-slate-500">Est. RUL (cycles)</div>
              <div className="mt-1 text-xl font-semibold">{fmtNum(detail.asset.latest_rul_pred, 1)}</div>
            </div>
            <div className="card">
              <div className="text-xs text-slate-500">Risk Score</div>
              <div className="mt-1 text-xl font-semibold">
                {detail.asset.latest_risk_score != null ? `${(detail.asset.latest_risk_score * 100).toFixed(1)}%` : "—"}
              </div>
            </div>
          </div>

          <div className="card">
            <h2 className="mb-1 text-sm font-semibold">
              {sensor} — {detail.sensor_metadata?.[sensor]?.description ?? "Sensor Reading"}
            </h2>
            <p className="mb-3 text-xs text-slate-500">
              Unit: {detail.sensor_metadata?.[sensor]?.unit ?? "-"} | Observed cycles: {detail.sensor_history?.length ?? 0}
            </p>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={detail.sensor_history ?? []}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.3} />
                  <XAxis dataKey="cycle" stroke="#94a3b8" fontSize={12} />
                  <YAxis domain={["auto", "auto"]} stroke="#94a3b8" fontSize={12} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", borderRadius: 8 }} />
                  <Line type="monotone" dataKey={sensor} stroke="#14b8a6" dot={false} strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
