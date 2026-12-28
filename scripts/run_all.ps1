# MaintenX AI — Local End-to-End Pipeline Runner (Windows PowerShell)
param(
  [string]$Subset = "FD001"
)

$ErrorActionPreference = "Stop"
Write-Host "=== 1. Verify NASA C-MAPSS Dataset ===" -ForegroundColor Cyan
python -m src.data.acquire --verify-only --subsets $Subset

Write-Host "=== 2. Dataset Audit & Leakage-Safe Engine Split ===" -ForegroundColor Cyan
python -m src.data.audit --subsets $Subset

Write-Host "=== 3. Train, Evaluate & Register Models ===" -ForegroundColor Cyan
python -m src.models.train --subset $Subset

Write-Host "=== 4. Drift Detector Verification ===" -ForegroundColor Cyan
python -m scripts.run_drift_test

Write-Host "=== 5. CPU Inference Benchmark ===" -ForegroundColor Cyan
python -m benchmarks.benchmark_inference --subset $Subset

Write-Host "=== 6. Run Automated Test Suite ===" -ForegroundColor Cyan
pytest tests/ -v

Write-Host "=== Done! Start API with: uvicorn backend.app.main:app --reload ===" -ForegroundColor Green
