import React from "react";
import { api, fmtNum } from "../lib/api";

export function ModelRegistry({ onPromoted }: { onPromoted: () => void }) {
  const [data, setData] = React.useState<any>(null);
  const [activeMeta, setActiveMeta] = React.useState<any>(null);
  const [approver, setApprover] = React.useState("Om Kiran Kadam");
  const [reason, setReason] = React.useState("Validation acceptance criteria verified.");
  const [msg, setMsg] = React.useState<string | null>(null);

  const load = React.useCallback(() => {
    api.models().then(setData).catch(() => {});
    api.activeModel().then(setActiveMeta).catch(() => setActiveMeta(null));
  }, []);

  React.useEffect(() => {
    load();
  }, [load]);

  const promote = async (version: string) => {
    setMsg(null);
    try {
      const res = await api.promoteModel({ version, approved_by: approver, reason });
      setMsg(`Promoted ${res.active_version} (human approval recorded).`);
      load();
      onPromoted();
    } catch (e: any) {
      setMsg(`Promotion failed: ${e.message}`);
    }
  };

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">MLOps & Model Registry</h1>
        <p className="text-xs text-slate-500">Approval-gated model lifecycle, provenance, and artifact checksums.</p>
      </div>

      {msg && <div className="card border-tealx-600/40 text-xs text-tealx-500">{msg}</div>}

      <div className="card">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold">Registered Models</h2>
          {data?.demo_mode && (
            <span className="badge-neutral">Read-Only Public Demo (promotion disabled on server)</span>
          )}
        </div>
        {!data?.demo_mode && (
          <div className="mb-3 flex flex-wrap gap-2 text-xs">
            <input value={approver} onChange={(e) => setApprover(e.target.value)} placeholder="Approved by" className="rounded border border-slate-300 bg-transparent px-2.5 py-1.5 dark:border-slate-700" />
            <input value={reason} onChange={(e) => setReason(e.target.value)} placeholder="Promotion reason" className="min-w-[260px] flex-1 rounded border border-slate-300 bg-transparent px-2.5 py-1.5 dark:border-slate-700" />
          </div>
        )}
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
              <tr>
                <th className="py-2 pr-3">Version</th>
                <th className="py-2 pr-3">Algorithm</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2 pr-3">Val RMSE</th>
                <th className="py-2 pr-3">Test RMSE</th>
                <th className="py-2 pr-3">Size (KB)</th>
                {!data?.demo_mode && <th className="py-2">Action</th>}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
              {(data?.models ?? []).map((m: any) => (
                <tr key={m.version}>
                  <td className="py-2 pr-3 font-mono">{m.version}</td>
                  <td className="py-2 pr-3">{m.algorithm}</td>
                  <td className="py-2 pr-3">
                    <span className={m.status === "active" ? "badge-healthy" : "badge-neutral"}>{m.status}</span>
                  </td>
                  <td className="py-2 pr-3">{fmtNum(m.val_rmse)}</td>
                  <td className="py-2 pr-3">{fmtNum(m.test_rmse_capped)}</td>
                  <td className="py-2 pr-3">{fmtNum(m.model_size_kb, 1)}</td>
                  {!data?.demo_mode && (
                    <td className="py-2">
                      <button className="btn-secondary py-1 text-xs" onClick={() => promote(m.version)}>
                        {m.status === "active" ? "Reload" : "Approve & Promote"}
                      </button>
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {activeMeta?.metadata && (
        <div className="card text-xs space-y-1.5">
          <h2 className="text-sm font-semibold">Active Model Provenance</h2>
          <div><span className="text-slate-500">Version:</span> <span className="font-mono">{activeMeta.metadata.version}</span></div>
          <div><span className="text-slate-500">SHA-256:</span> <span className="font-mono break-all">{activeMeta.metadata.model_sha256}</span></div>
          <div><span className="text-slate-500">Selection Criterion:</span> {activeMeta.metadata.selection_criterion}</div>
          <div><span className="text-slate-500">Trained At (UTC):</span> {activeMeta.metadata.trained_at_utc}</div>
          <div><span className="text-slate-500">Engineered Features:</span> {activeMeta.metadata.feature_pipeline?.n_features}</div>
          <div><span className="text-slate-500">Dropped Constant Raw Cols:</span> {(activeMeta.metadata.feature_pipeline?.dropped_raw_cols ?? []).join(", ")}</div>
        </div>
      )}
    </div>
  );
}
