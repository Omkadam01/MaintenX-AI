import React from "react";
import { Shell, PageKey } from "./components/Shell";
import { api } from "./lib/api";
import { FleetOverview } from "./pages/FleetOverview";
import { AssetExplorer } from "./pages/AssetExplorer";
import { PredictiveMaintenance } from "./pages/PredictiveMaintenance";
import { SensorReplay } from "./pages/SensorReplay";
import { ModelPerformance } from "./pages/ModelPerformance";
import { ModelRegistry } from "./pages/ModelRegistry";
import { MonitoringDrift } from "./pages/MonitoringDrift";
import { AlertsMaintenance } from "./pages/AlertsMaintenance";
import { DataIngestion } from "./pages/DataIngestion";
import { Explainability } from "./pages/Explainability";
import { SettingsAudit } from "./pages/SettingsAudit";
import { WhatIfPlanner } from "./pages/WhatIfPlanner";

export function App() {
  const [page, setPage] = React.useState<PageKey>("fleet");
  const [selectedAsset, setSelectedAsset] = React.useState<string>("FD001-E001");
  const [darkMode, setDarkMode] = React.useState<boolean>(() => {
    try {
      const saved = localStorage.getItem("maintenx_theme");
      return saved ? saved === "dark" : true;
    } catch {
      return true;
    }
  });
  const [modelStatus, setModelStatus] = React.useState<{ ready: boolean; version?: string; demoMode?: boolean }>({ ready: false });

  const refreshStatus = React.useCallback(() => {
    Promise.all([api.ready(), api.systemInfo().catch(() => ({}))])
      .then(([r, sys]) => setModelStatus({ ready: true, version: r.model_version, demoMode: Boolean(sys?.demo_mode) }))
      .catch(() => setModelStatus({ ready: false }));
  }, []);

  React.useEffect(() => {
    refreshStatus();
  }, [refreshStatus]);

  React.useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
    try {
      localStorage.setItem("maintenx_theme", darkMode ? "dark" : "light");
    } catch {
      // ignore storage errors
    }
  }, [darkMode]);

  const handleSelectAsset = (id: string) => {
    setSelectedAsset(id);
    setPage("explorer");
  };

  return (
    <Shell
      activePage={page}
      onNavigate={setPage}
      modelStatus={modelStatus}
      darkMode={darkMode}
      onToggleTheme={() => setDarkMode((d) => !d)}
    >
      {page === "fleet" && <FleetOverview onSelectAsset={handleSelectAsset} />}
      {page === "explorer" && <AssetExplorer initialAssetId={selectedAsset} />}
      {page === "predictive" && <PredictiveMaintenance />}
      {page === "replay" && <SensorReplay />}
      {page === "ingest" && <DataIngestion />}
      {page === "whatif" && <WhatIfPlanner />}
      {page === "performance" && <ModelPerformance />}
      {page === "registry" && <ModelRegistry onPromoted={refreshStatus} />}
      {page === "monitoring" && <MonitoringDrift />}
      {page === "alerts" && <AlertsMaintenance />}
      {page === "explainability" && <Explainability />}
      {page === "settings" && <SettingsAudit />}
    </Shell>
  );
}

export default App;
