import React from "react";
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Area, ComposedChart } from "recharts";
import { Pause, Play, RotateCcw } from "lucide-react";
import { api, fmtNum, healthBadgeClass } from "../lib/api";

export function SensorReplay() {
  const [unitNr, setUnitNr] = React.useState(1);
  const [speedMs, setSpeedMs] = React.useState(250);
  const [trajectory, setTrajectory] = React.useState<any>(null);
  const [cursor, setCursor] = React.useState(1);
  const [playing, setPlaying] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  const loadEngine = React.useCallback((u: number) => {
    setPlaying(false);
    setError(null);
    api
      .replayEngine(u, "FD001", true)
      .then((d) => {
        setTrajectory(d);
        setCursor(1);
      })
      .catch((e) => setError(e.message));
  }, []);

  React.useEffect(() => {
    loadEngine(unitNr);
  }, [unitNr, loadEngine]);

  React.useEffect(() => {
    if (!playing || !trajectory) return;
    const total = trajectory.observations.length;
    if (cursor >= total) {
      setPlaying(false);
      return;
    }
    const timer = setTimeout(() => setCursor((c) => Math.min(total, c + 1)), speedMs);
    return () => clearTimeout(timer);
  }, [playing, cursor, speedMs, trajectory]);

  const series = React.useMemo(() => {
    if (!trajectory) return [];
    return trajectory.observations.slice(0, cursor).map((obs: any, i: number) => ({
      cycle: obs.cycle,
      sensor_4: obs.sensor_4,
      pred_rul: trajectory.predictions?.[i]?.predicted_rul_cycles,
      lower: trajectory.predictions?.[i]?.conformal_lower_cycles,
      upper: trajectory.predictions?.[i]?.conformal_upper_cycles,
    }));
  }, [trajectory, cursor]);

  const latestPred = trajectory?.predictions?.[Math.max(0, cursor - 1)];

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-2 text-xs text-amber-800 dark:text-amber-200">
        <strong>Simulation / Historical Dataset Replay:</strong> Replays recorded NASA C-MAPSS test trajectories sequentially with real trained model predictions. No future RUL target is exposed to the model.
      </div>

      <div className="card flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-2">
          <label className="text-xs text-slate-500">Engine:</label>
          <input
            type="number"
            min={1}
            max={100}
            value={unitNr}
            onChange={(e) => setUnitNr(Math.max(1, Math.min(100, Number(e.target.value))))}
            className="w-20 rounded border border-slate-300 bg-transparent px-2 py-1 text-sm dark:border-slate-700"
          />
        </div>
        <div className="flex items-center gap-2">
          <label className="text-xs text-slate-500">Speed:</label>
          <select
            value={speedMs}
            onChange={(e) => setSpeedMs(Number(e.target.value))}
            className="rounded border border-slate-300 bg-white px-2 py-1 text-xs dark:border-slate-700 dark:bg-navy-800"
          >
            <option value={500}>Slow (2 Hz)</option>
            <option value={250}>Normal (4 Hz)</option>
            <option value={100}>Fast (10 Hz)</option>
          </select>
        </div>
        <button className="btn-primary" onClick={() => setPlaying((p) => !p)} disabled={!trajectory}>
          {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
          {playing ? "Pause" : cursor >= (trajectory?.n_cycles ?? 0) ? "Replay" : "Start / Resume"}
        </button>
        <button
          className="btn-secondary"
          onClick={() => {
            setPlaying(false);
            setCursor(1);
          }}
        >
          <RotateCcw className="h-4 w-4" /> Reset
        </button>
        <div className="ml-auto text-xs text-slate-500">
          Cycle {cursor} / {trajectory?.n_cycles ?? "—"}
        </div>
      </div>

      {error && <div className="card text-sm text-rose-400">{error}</div>}

      {latestPred && (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <div className="card">
            <div className="text-xs text-slate-500">Current Cycle</div>
            <div className="mt-1 text-xl font-semibold">{latestPred.cycle}</div>
          </div>
          <div className="card">
            <div className="text-xs text-slate-500">Predicted RUL</div>
            <div className="mt-1 text-xl font-semibold text-tealx-500">{fmtNum(latestPred.predicted_rul_cycles, 1)} cyc</div>
          </div>
          <div className="card">
            <div className="text-xs text-slate-500">Risk Score</div>
            <div className="mt-1 text-xl font-semibold">{((latestPred.failure_risk_score ?? 0) * 100).toFixed(1)}%</div>
          </div>
          <div className="card">
            <div className="text-xs text-slate-500">Health Status</div>
            <div className="mt-1">
              <span className={healthBadgeClass(latestPred.health_status)}>{latestPred.health_status}</span>
            </div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="card">
          <h2 className="mb-2 text-sm font-semibold">Model-Predicted RUL Trajectory</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={series}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.3} />
                <XAxis dataKey="cycle" stroke="#94a3b8" fontSize={11} />
                <YAxis domain={[0, 140]} stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", borderRadius: 8 }} />
                <Area type="monotone" dataKey="upper" stroke="none" fill="#14b8a6" fillOpacity={0.12} />
                <Line type="monotone" dataKey="pred_rul" stroke="#14b8a6" dot={false} strokeWidth={2} name="Pred RUL" />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <h2 className="mb-2 text-sm font-semibold">Live Sensor Stream: sensor_4 (T50 LPT Outlet)</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={series}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.3} />
                <XAxis dataKey="cycle" stroke="#94a3b8" fontSize={11} />
                <YAxis domain={["auto", "auto"]} stroke="#94a3b8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", borderRadius: 8 }} />
                <Line type="monotone" dataKey="sensor_4" stroke="#f59e0b" dot={false} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
