import React from "react";
import { api } from "../lib/api";

export function SettingsAudit() {
  const [reports, setReports] = React.useState<any>(null);
  const [audit, setAudit] = React.useState<any[]>([]);

  React.useEffect(() => {
    api.reports().then(setReports).catch(() => {});
    api.audit().then((r) => setAudit(r.events ?? [])).catch(() => {});
  }, []);

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Settings, Provenance & Audit Trail</h1>
        <p className="text-xs text-slate-500">System provenance, dataset citation, security posture, and immutable event log.</p>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="card text-xs space-y-2">
          <h2 className="text-sm font-semibold">Dataset Provenance</h2>
          <div><span className="text-slate-500">Dataset:</span> {reports?.dataset_provenance?.dataset ?? "NASA C-MAPSS"}</div>
          <div><span className="text-slate-500">Subsets Verified:</span> {(reports?.dataset_provenance?.subsets_verified ?? []).join(", ")}</div>
          <div><span className="text-slate-500">Acquired UTC:</span> {reports?.dataset_provenance?.acquired_at_utc ?? "—"}</div>
          <p className="text-slate-500">{reports?.dataset_provenance?.usage_conditions}</p>
        </div>

        <div className="card text-xs space-y-2">
          <h2 className="text-sm font-semibold">Scope & Security Notes</h2>
          <p className="text-slate-500">• MaintenX AI is an engineering decision-support prototype and does NOT control physical machinery.</p>
          <p className="text-slate-500">• Strict input validation rejects NaN/Inf/missing sensor fields and enforces request payload size limits.</p>
          <p className="text-slate-500">• Configure <code className="text-tealx-500">MAINTENX_API_KEY</code> and restricted <code className="text-tealx-500">CORS_ORIGINS</code> before any external deployment.</p>
        </div>
      </div>

      <div className="card text-xs">
        <h2 className="mb-2 text-sm font-semibold">Recent Audit Events ({audit.length})</h2>
        <div className="max-h-80 overflow-y-auto space-y-1.5">
          {audit.length === 0 ? (
            <p className="text-slate-500">No audit events recorded yet.</p>
          ) : (
            audit.map((ev) => (
              <div key={ev.id} className="flex flex-wrap justify-between gap-2 border-b border-slate-100 py-1.5 dark:border-slate-800/70">
                <div>
                  <span className="font-mono text-tealx-500">{ev.event_type}</span>{" "}
                  <span className="text-slate-500">by {ev.actor}</span>
                  <div className="text-slate-400">{ev.details}</div>
                </div>
                <span className="text-[11px] text-slate-500">{ev.created_at}</span>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
