import React from "react";
import { Download, FileCheck2, ShieldAlert, Upload } from "lucide-react";
import { api, fmtNum, healthBadgeClass } from "../lib/api";

export function DataIngestion() {
  const [csvText, setCsvText] = React.useState("");
  const [runInference, setRunInference] = React.useState(true);
  const [result, setResult] = React.useState<any>(null);
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  const handleFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > 2 * 1024 * 1024) {
      setError("File exceeds 2 MB demo upload limit.");
      return;
    }
    const text = await file.text();
    setCsvText(text);
    setError(null);
  };

  const loadSample = async () => {
    setError(null);
    try {
      const res = await fetch(api.sampleCsvUrl());
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setCsvText(await res.text());
    } catch (e: any) {
      setError(e.message);
    }
  };

  const validate = async () => {
    if (!csvText.trim()) {
      setError("Upload a CSV file or load the sample C-MAPSS CSV first.");
      return;
    }
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await api.validateCsv({ csv_text: csvText, run_inference: runInference });
      setResult(res);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Compatible Sensor Data Ingestion</h1>
          <p className="text-xs text-slate-500">
            In-memory CSV validation against the 26-column NASA C-MAPSS schema. Uploaded data is <strong>never persisted</strong> or shared across users.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <a href={api.sampleCsvUrl()} className="btn-secondary">
            <Download className="h-4 w-4" /> Download Sample CSV
          </a>
          <button className="btn-secondary" onClick={loadSample}>
            Load Sample Into Editor
          </button>
        </div>
      </div>

      <div className="card space-y-3 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <label className="btn-secondary cursor-pointer">
            <Upload className="h-4 w-4" /> Choose CSV File (max 2 MB / 500 rows)
            <input type="file" accept=".csv,text/csv" className="hidden" onChange={handleFile} />
          </label>
          <label className="flex items-center gap-2 text-slate-600 dark:text-slate-300">
            <input
              type="checkbox"
              checked={runInference}
              onChange={(e) => setRunInference(e.target.checked)}
              className="rounded border-slate-400"
            />
            Run RUL inference if schema is strictly compatible
          </label>
        </div>

        <textarea
          rows={6}
          value={csvText}
          onChange={(e) => setCsvText(e.target.value)}
          placeholder="Paste CSV content with header: unit_nr,cycle,op_setting_1..3,sensor_1..21"
          className="w-full rounded-lg border border-slate-300 bg-transparent p-2.5 font-mono text-[11px] dark:border-slate-700"
        />

        <button className="btn-primary" onClick={validate} disabled={loading}>
          <FileCheck2 className="h-4 w-4" /> {loading ? "Validating..." : "Validate Compatibility"}
        </button>
      </div>

      {error && (
        <div className="card border-rose-500/40 text-xs text-rose-500">{error}</div>
      )}

      {result && (
        <div className="space-y-4">
          <div className={`card text-xs ${result.compatible ? "border-emerald-500/40" : "border-rose-500/40"}`}>
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 font-semibold">
                {result.compatible ? (
                  <FileCheck2 className="h-4 w-4 text-emerald-500" />
                ) : (
                  <ShieldAlert className="h-4 w-4 text-rose-500" />
                )}
                <span>{result.compatible ? "Compatible C-MAPSS Schema" : "Rejected — Incompatible or Invalid CSV"}</span>
              </div>
              <span className="text-slate-500">{result.row_count} rows | persisted: false</span>
            </div>
            {result.errors?.length > 0 && (
              <ul className="mt-2 list-disc space-y-1 pl-5 text-rose-500">
                {result.errors.map((err: string, i: number) => (
                  <li key={i}>{err}</li>
                ))}
              </ul>
            )}
            {result.warnings?.length > 0 && (
              <ul className="mt-2 list-disc space-y-1 pl-5 text-amber-500">
                {result.warnings.map((w: string, i: number) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            )}
          </div>

          {result.predictions?.length > 0 && (
            <div className="card overflow-x-auto text-xs">
              <h2 className="mb-2 text-sm font-semibold">In-Memory Inference Results ({result.model_version})</h2>
              <table className="w-full text-left">
                <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                  <tr>
                    <th className="py-1.5 pr-3">Unit</th>
                    <th className="py-1.5 pr-3">Cycle</th>
                    <th className="py-1.5 pr-3">Status</th>
                    <th className="py-1.5 pr-3">Predicted RUL</th>
                    <th className="py-1.5 pr-3">Conformal Range</th>
                    <th className="py-1.5">Risk Score</th>
                  </tr>
                </thead>
                <tbody>
                  {result.predictions.map((p: any) => (
                    <tr key={p.unit_nr} className="border-b border-slate-100 dark:border-slate-800/60">
                      <td className="py-1.5 pr-3 font-medium">E{String(p.unit_nr).padStart(3, "0")}</td>
                      <td className="py-1.5 pr-3">{p.cycle}</td>
                      <td className="py-1.5 pr-3"><span className={healthBadgeClass(p.health_status)}>{p.health_status}</span></td>
                      <td className="py-1.5 pr-3 font-semibold">{fmtNum(p.predicted_rul_cycles, 1)} cyc</td>
                      <td className="py-1.5 pr-3">[{fmtNum(p.conformal_lower_cycles, 1)}, {fmtNum(p.conformal_upper_cycles, 1)}]</td>
                      <td className="py-1.5">{p.failure_risk_score != null ? `${(p.failure_risk_score * 100).toFixed(1)}%` : "—"}</td>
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
