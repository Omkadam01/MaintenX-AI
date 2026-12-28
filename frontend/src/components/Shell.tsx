import React from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Cpu,
  Gauge,
  GitBranch,
  Layers,
  Menu,
  Moon,
  PlayCircle,
  Settings,
  ShieldCheck,
  SlidersHorizontal,
  Sun,
  Upload,
  Wrench,
  X,
} from "lucide-react";

export type PageKey =
  | "fleet"
  | "explorer"
  | "predictive"
  | "replay"
  | "ingest"
  | "whatif"
  | "performance"
  | "registry"
  | "monitoring"
  | "alerts"
  | "explainability"
  | "settings";

const NAV_ITEMS: { key: PageKey; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { key: "fleet", label: "Operations Overview", icon: Gauge },
  { key: "explorer", label: "Asset Explorer", icon: Cpu },
  { key: "predictive", label: "RUL Forecasting", icon: Wrench },
  { key: "replay", label: "Sensor Replay", icon: PlayCircle },
  { key: "ingest", label: "Data Ingestion", icon: Upload },
  { key: "whatif", label: "What-If Planner", icon: SlidersHorizontal },
  { key: "performance", label: "Model Performance", icon: BarChart3 },
  { key: "registry", label: "MLOps & Registry", icon: GitBranch },
  { key: "monitoring", label: "Monitoring & Drift", icon: Activity },
  { key: "alerts", label: "Alerts & Reports", icon: AlertTriangle },
  { key: "explainability", label: "Explainability", icon: Layers },
  { key: "settings", label: "Settings & Audit", icon: Settings },
];

interface ShellProps {
  activePage: PageKey;
  onNavigate: (page: PageKey) => void;
  modelStatus: { ready: boolean; version?: string; demoMode?: boolean };
  darkMode: boolean;
  onToggleTheme: () => void;
  children: React.ReactNode;
}

export function Shell({ activePage, onNavigate, modelStatus, darkMode, onToggleTheme, children }: ShellProps) {
  const [mobileOpen, setMobileOpen] = React.useState(false);

  const navContent = (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-2.5 border-b border-slate-200 px-4 py-4 dark:border-slate-800">
        <img src="/favicon.svg" alt="MaintenX AI logo" className="h-9 w-9 shrink-0 rounded-lg" />
        <div>
          <div className="text-sm font-semibold tracking-tight text-slate-900 dark:text-white">
            Mainten<span className="text-tealx-600 dark:text-tealx-500">X</span> AI
          </div>
          <div className="text-[10.5px] text-slate-500 dark:text-slate-400">Industrial Asset Intelligence</div>
        </div>
      </div>

      <nav className="flex-1 space-y-0.5 overflow-y-auto px-2 py-3">
        {NAV_ITEMS.map(({ key, label, icon: Icon }) => {
          const active = key === activePage;
          return (
            <button
              key={key}
              onClick={() => {
                onNavigate(key);
                setMobileOpen(false);
              }}
              className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-sm transition ${
                active
                  ? "bg-tealx-700/15 font-medium text-tealx-700 dark:text-tealx-500"
                  : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-navy-800"
              }`}
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span className="truncate">{label}</span>
            </button>
          );
        })}
      </nav>

      <div className="border-t border-slate-200 p-3 text-[11px] text-slate-500 dark:border-slate-800 dark:text-slate-400">
        <div className="flex items-center gap-1.5 font-medium text-slate-700 dark:text-slate-300">
          <ShieldCheck className="h-3.5 w-3.5 text-tealx-600" />
          Decision-Support Prototype
        </div>
        <p className="mt-1 leading-relaxed">
          Data source: NASA C-MAPSS simulation. Not a certified industrial control system.
        </p>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-slate-50 dark:bg-navy-950">
      <aside className="hidden w-60 shrink-0 border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-navy-900 lg:block">
        {navContent}
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/60" onClick={() => setMobileOpen(false)} />
          <aside className="relative z-10 w-64 bg-white dark:bg-navy-900">
            <button
              className="absolute right-3 top-3 rounded p-1 text-slate-500 hover:bg-slate-100 dark:hover:bg-navy-800"
              onClick={() => setMobileOpen(false)}
              aria-label="Close navigation"
            >
              <X className="h-5 w-5" />
            </button>
            {navContent}
          </aside>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-14 items-center justify-between border-b border-slate-200 bg-white/95 px-4 backdrop-blur dark:border-slate-800 dark:bg-navy-900/95">
          <div className="flex items-center gap-3">
            <button
              className="rounded-lg p-1.5 text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-navy-800 lg:hidden"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="text-sm font-medium text-slate-800 dark:text-slate-200">
              {NAV_ITEMS.find((n) => n.key === activePage)?.label}
            </div>
            <span className="hidden rounded-full bg-amber-500/15 px-2.5 py-0.5 text-[11px] font-medium text-amber-700 dark:text-amber-300 sm:inline-flex">
              Simulation / Historical Dataset
            </span>
          </div>

          <div className="flex items-center gap-2">
            {modelStatus.demoMode && (
              <span className="hidden rounded-full bg-slate-500/15 px-2.5 py-0.5 text-[11px] font-medium text-slate-600 dark:text-slate-300 md:inline-flex">
                Public Demo (Read-Only)
              </span>
            )}
            <span className={modelStatus.ready ? "badge-healthy" : "badge-critical"}>
              {modelStatus.ready ? `Model Ready: ${modelStatus.version ?? "active"}` : "Model Unavailable"}
            </span>
            <button
              onClick={onToggleTheme}
              className="rounded-lg border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-navy-800"
              aria-label="Toggle theme"
            >
              {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        <main className="flex-1 p-4 md:p-6">{children}</main>
      </div>
    </div>
  );
}
