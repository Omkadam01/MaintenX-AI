const API_BASE = (import.meta as unknown as { env?: { VITE_API_BASE_URL?: string } }).env?.VITE_API_BASE_URL ?? "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail ?? JSON.stringify(body);
    } catch {
      // keep status text
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string; version: string; environment: string }>("/health"),
  ready: () => request<{ status: string; model_version: string; algorithm: string; loaded_at_utc: string }>("/ready"),
  systemInfo: () => request<any>("/api/v1/system/info"),
  assets: () => request<any>("/api/v1/assets"),
  assetDetail: (id: string) => request<any>(`/api/v1/assets/${encodeURIComponent(id)}`),
  replayEngine: (unitNr: number, subset = "FD001", scoreWithModel = true) =>
    request<any>(`/api/v1/replay/engines/${unitNr}?subset=${subset}&score_with_model=${scoreWithModel}`),
  predictRul: (payload: { observation: Record<string, number>; history?: Record<string, number>[]; source?: string }) =>
    request<any>("/api/v1/predict/rul", { method: "POST", body: JSON.stringify(payload) }),
  validateCsv: (payload: { csv_text: string; run_inference: boolean }) =>
    request<any>("/api/v1/ingest/validate", { method: "POST", body: JSON.stringify(payload) }),
  sampleCsvUrl: () => `${API_BASE}/api/v1/ingest/sample-csv`,
  fleetCsvUrl: () => `${API_BASE}/api/v1/reports/fleet.csv`,
  fleetHtmlUrl: () => `${API_BASE}/api/v1/reports/fleet.html`,
  models: () => request<any>("/api/v1/models"),
  activeModel: () => request<any>("/api/v1/models/active"),
  promoteModel: (payload: { version: string; approved_by: string; reason: string }) =>
    request<any>("/api/v1/models/promote", { method: "POST", body: JSON.stringify(payload) }),
  monitoring: () => request<any>("/api/v1/monitoring"),
  alerts: (status?: string) => request<any>(`/api/v1/alerts${status ? `?status=${status}` : ""}`),
  acknowledgeAlert: (id: number, acknowledged_by: string, note?: string) =>
    request<any>(`/api/v1/alerts/${id}/acknowledge`, { method: "POST", body: JSON.stringify({ acknowledged_by, note }) }),
  maintenance: () => request<any>("/api/v1/maintenance"),
  createMaintenance: (payload: {
    asset_id: string;
    action_type: "inspection" | "preventive" | "corrective";
    priority: "low" | "medium" | "high" | "critical";
    summary: string;
    technician: string;
  }) => request<any>("/api/v1/maintenance", { method: "POST", body: JSON.stringify(payload) }),
  explainability: (subset = "FD001") => request<any>(`/api/v1/explainability?subset=${subset}`),
  reports: () => request<any>("/api/v1/reports"),
  audit: () => request<any>("/api/v1/audit"),
};

export function healthBadgeClass(status?: string): string {
  if (status === "healthy") return "badge-healthy";
  if (status === "warning") return "badge-warning";
  if (status === "critical") return "badge-critical";
  return "badge-neutral";
}

export function fmtNum(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return val.toFixed(digits);
}
