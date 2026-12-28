import React from "react";
import { api, fmtNum, healthBadgeClass } from "../lib/api";

export function WhatIfPlanner() {
  const [assets, setAssets] = React.useState<any[]>([]);
  const [warningThreshold, setWarningThreshold] = React.useState(35);
  const [criticalThreshold, setCriticalThreshold] = React.useState(15);
  const [plannedCost, setPlannedCost] = React.useState(1500);
  const [unplannedCost, setUnplannedCost] = React.useState(8000);

  React.useEffect(() => {
    api.assets().then((d) => setAssets(d.assets ?? [])).catch(() => {});
  }, []);

  const evaluated = React.useMemo(() => {
    return assets
      .map((a) => {
        const rul = a.latest_rul_pred ?? 999;
        const lower = a.conformal_lower ?? rul;
        const policyStatus =
          lower <= criticalThreshold ? "critical" : rul <= warningThreshold ? "warning" : "healthy";
        return { ...a, policyStatus };
      })
      .sort((a, b) => (a.latest_rul_pred ?? 999) - (b.latest_rul_pred ?? 999));
  }, [assets, warningThreshold, criticalThreshold]);

  const nCrit = evaluated.filter((e) => e.policyStatus === "critical").length;
  const nWarn = evaluated.filter((e) => e.policyStatus === "warning").length;
  const scheduledBudget = (nCrit + nWarn) * plannedCost;
  const illustrativeReactiveExposure = nCrit * unplannedCost;

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-2 text-xs text-amber-800 dark:text-amber-200">
        <strong>Hypothetical Policy Explorer:</strong> All financial and threshold values below are <em>user-specified illustrative assumptions</em> — not validated industrial savings or causal physical simulations.
      </div>

      <div className="card grid grid-cols-1 gap-4 text-xs md:grid-cols-2 lg:grid-cols-4">
        <div>
          <label className="block text-slate-500">Warning RUL Threshold (cycles): <strong>{warningThreshold}</strong></label>
          <input type="range" min={15} max={80} value={warningThreshold} onChange={(e) => setWarningThreshold(Number(e.target.value))} className="mt-1 w-full" />
        </div>
        <div>
          <label className="block text-slate-500">Critical Lower-Bound Threshold (cycles): <strong>{criticalThreshold}</strong></label>
          <input type="range" min={0} max={45} value={criticalThreshold} onChange={(e) => setCriticalThreshold(Number(e.target.value))} className="mt-1 w-full" />
        </div>
        <div>
          <label className="block text-slate-500">Assumed Planned Inspection Cost ($)</label>
          <input type="number" min={0} value={plannedCost} onChange={(e) => setPlannedCost(Number(e.target.value))} className="mt-1 w-full rounded border border-slate-300 bg-transparent px-2 py-1 dark:border-slate-700" />
        </div>
        <div>
          <label className="block text-slate-500">Assumed Unplanned Failure Cost ($)</label>
          <input type="number" min={0} value={unplannedCost} onChange={(e) => setUnplannedCost(Number(e.target.value))} className="mt-1 w-full rounded border border-slate-300 bg-transparent px-2 py-1 dark:border-slate-700" />
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <div className="card">
          <div className="text-xs text-slate-500">Flagged Critical (lower bound)</div>
          <div className="mt-1 text-2xl font-semibold text-rose-500">{nCrit}</div>
        </div>
        <div className="card">
          <div className="text-xs text-slate-500">Flagged Warning (point RUL)</div>
          <div className="mt-1 text-2xl font-semibold text-amber-500">{nWarn}</div>
        </div>
        <div className="card">
          <div className="text-xs text-slate-500">Illustrative Planned Budget</div>
          <div className="mt-1 text-2xl font-semibold">${scheduledBudget.toLocaleString()}</div>
        </div>
        <div className="card">
          <div className="text-xs text-slate-500">Illustrative Reactive Exposure</div>
          <div className="mt-1 text-2xl font-semibold text-slate-400">${illustrativeReactiveExposure.toLocaleString()}</div>
        </div>
      </div>

      <div className="card overflow-x-auto text-xs">
        <h2 className="mb-2 text-sm font-semibold">Priority Queue Under Current Hypothetical Policy (Top 20)</h2>
        <table className="w-full text-left">
          <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
            <tr>
              <th className="py-1.5 pr-3">Asset</th>
              <th className="py-1.5 pr-3">Policy Status</th>
              <th className="py-1.5 pr-3">Point Est. RUL</th>
              <th className="py-1.5 pr-3">Conformal Lower</th>
              <th className="py-1.5">Advisory Action</th>
            </tr>
          </thead>
          <tbody>
            {evaluated.slice(0, 20).map((e) => (
              <tr key={e.asset_id} className="border-b border-slate-100 dark:border-slate-800/60">
                <td className="py-1.5 pr-3 font-medium">{e.asset_id}</td>
                <td className="py-1.5 pr-3"><span className={healthBadgeClass(e.policyStatus)}>{e.policyStatus}</span></td>
                <td className="py-1.5 pr-3">{fmtNum(e.latest_rul_pred, 1)} cyc</td>
                <td className="py-1.5 pr-3">{fmtNum(e.conformal_lower, 1)} cyc</td>
                <td className="py-1.5 text-slate-500">
                  {e.policyStatus === "critical" ? "Prioritize immediate inspection review" : e.policyStatus === "warning" ? "Plan preventive inspection window" : "Continue routine monitoring"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
