import React from "react";
import { Download } from "lucide-react";
import { api, fmtNum, healthBadgeClass } from "../lib/api";

export function AlertsMaintenance() {
  const [alerts, setAlerts] = React.useState<any[]>([]);
  const [records, setRecords] = React.useState<any[]>([]);
  const [demoMode, setDemoMode] = React.useState<boolean>(false);
  const [assetId, setAssetId] = React.useState("FD001-E001");
  const [actionType, setActionType] = React.useState<"inspection" | "preventive" | "corrective">("inspection");
  const [priority, setPriority] = React.useState<"low" | "medium" | "high" | "critical">("high");
  const [summary, setSummary] = React.useState("");
  const [technician, setTechnician] = React.useState("Om Kiran Kadam");
  const [msg, setMsg] = React.useState<string | null>(null);

  const load = React.useCallback(() => {
    api.alerts().then((r) => setAlerts(r.alerts ?? [])).catch(() => {});
    api.maintenance().then((r) => setRecords(r.records ?? [])).catch(() => {});
    api.systemInfo().then((r) => setDemoMode(Boolean(r?.demo_mode))).catch(() => {});
  }, []);

  React.useEffect(() => {
    load();
  }, [load]);

  const ack = async (id: number) => {
    await api.acknowledgeAlert(id, technician, "Acknowledged in MaintenX AI dashboard.");
    load();
  };

  const submitMaint = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!summary.trim()) return;
    await api.createMaintenance({ asset_id: assetId, action_type: actionType, priority, summary, technician });
    setSummary("");
    setMsg("Maintenance work item recorded.");
    load();
  };

  const exportJson = async () => {
    const rep = await api.reports();
    const blob = new Blob([JSON.stringify(rep, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "maintenx_ai_report.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold">Alerts & Maintenance Queue</h1>
          <p className="text-xs text-slate-500">Review open warnings, acknowledge alerts, log maintenance decisions, and export reports.</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <a href={api.fleetCsvUrl()} className="btn-secondary">
            <Download className="h-4 w-4" /> CSV Report
          </a>
          <a href={api.fleetHtmlUrl()} target="_blank" rel="noreferrer" className="btn-secondary">
            <Download className="h-4 w-4" /> Printable HTML/PDF
          </a>
          <button className="btn-secondary" onClick={exportJson}>
            <Download className="h-4 w-4" /> Export JSON
          </button>
        </div>
      </div>

      {msg && <div className="card border-tealx-600/40 text-xs text-tealx-500">{msg}</div>}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="card space-y-2">
          <h2 className="text-sm font-semibold">Alerts ({alerts.length})</h2>
          <div className="max-h-96 space-y-2 overflow-y-auto">
            {alerts.length === 0 ? (
              <p className="text-xs text-slate-500">No alerts recorded.</p>
            ) : (
              alerts.map((a) => (
                <div key={a.id} className="rounded-lg border border-slate-200 p-3 text-xs dark:border-slate-800">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold">{a.asset_id} — RUL {fmtNum(a.predicted_rul, 1)} cyc</span>
                    <span className={healthBadgeClass(a.severity)}>{a.severity}</span>
                  </div>
                  <p className="mt-1 text-slate-500">{a.message}</p>
                  <div className="mt-2 flex items-center justify-between">
                    <span className="text-[11px] text-slate-400">Status: {a.status}</span>
                    {a.status === "open" && !demoMode && (
                      <button className="btn-secondary py-1 text-[11px]" onClick={() => ack(a.id)}>
                        Acknowledge
                      </button>
                    )}
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        <div className="space-y-4">
          {demoMode ? (
            <div className="card text-xs text-slate-500">
              <h2 className="mb-1 text-sm font-semibold text-slate-800 dark:text-slate-200">Public Demo Mode (Read-Only)</h2>
              Alert acknowledgment and creating persistent maintenance work items are disabled for anonymous public visitors (enforced on the backend with HTTP 403). Export CSV, printable HTML/PDF, and JSON reports using the buttons above.
            </div>
          ) : (
          <form className="card space-y-3 text-xs" onSubmit={submitMaint}>
            <h2 className="text-sm font-semibold">Log Maintenance Action</h2>
            <div className="grid grid-cols-2 gap-2">
              <input value={assetId} onChange={(e) => setAssetId(e.target.value)} placeholder="Asset ID" className="rounded border border-slate-300 bg-transparent px-2.5 py-1.5 dark:border-slate-700" />
              <input value={technician} onChange={(e) => setTechnician(e.target.value)} placeholder="Engineer / Tech" className="rounded border border-slate-300 bg-transparent px-2.5 py-1.5 dark:border-slate-700" />
              <select value={actionType} onChange={(e) => setActionType(e.target.value as any)} className="rounded border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-navy-800">
                <option value="inspection">Inspection</option>
                <option value="preventive">Preventive</option>
                <option value="corrective">Corrective</option>
              </select>
              <select value={priority} onChange={(e) => setPriority(e.target.value as any)} className="rounded border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-navy-800">
                <option value="low">Low</option>
                <option value="medium">Medium</option>
                <option value="high">High</option>
                <option value="critical">Critical</option>
              </select>
            </div>
            <textarea
              rows={2}
              value={summary}
              onChange={(e) => setSummary(e.target.value)}
              placeholder="Describe inspection scope or maintenance finding..."
              className="w-full rounded border border-slate-300 bg-transparent px-2.5 py-1.5 dark:border-slate-700"
            />
            <button type="submit" className="btn-primary">Create Work Item</button>
          </form>
          )}

          <div className="card space-y-2 text-xs">
            <h2 className="text-sm font-semibold">Maintenance History ({records.length})</h2>
            <div className="max-h-56 space-y-2 overflow-y-auto">
              {records.map((r) => (
                <div key={r.id} className="rounded border border-slate-200 p-2 dark:border-slate-800">
                  <div className="flex justify-between font-medium">
                    <span>{r.asset_id} ({r.action_type})</span>
                    <span className="uppercase text-[10px] text-amber-500">{r.priority}</span>
                  </div>
                  <p className="mt-1 text-slate-500">{r.summary}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
