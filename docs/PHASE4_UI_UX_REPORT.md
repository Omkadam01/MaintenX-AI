# Phase 4 UI/UX Report — MaintenX AI

## Design System Decisions
- **Restrained industrial aesthetic:** Dark navy (`#070b14`, `#0f172a`), slate surfaces, steel borders, muted teal primary accent (`#0f766e` / `#14b8a6`), semantic status colors (`emerald` healthy, `amber` warning/simulation notice, `rose` critical).
- **No decorative clutter:** Zero purple/blue AI gradients, zero glassmorphism blobs, zero fake testimonials or stock imagery.
- **Persistent theme:** Light/dark mode saved to `localStorage` (`maintenx_theme`).
- **Honest labeling:** Prominent `Simulation / Historical Dataset` badge, `Public Demo (Read-Only)` pill when `MAINTENX_DEMO_MODE=true`, and explicit advisory banners on Sensor Replay and What-If Planner.

## Upgraded Navigation (12 Focused Workflows)
1. Operations Overview
2. Asset Explorer
3. RUL Forecasting
4. Sensor Replay *(historical trajectory, zero future RUL exposure)*
5. **Data Ingestion** *(new — sample CSV download, strict C-MAPSS compatibility validation, zero persistence)*
6. **What-If Planner** *(new — hypothetical policy & cost explorer clearly labeled illustrative)*
7. Model Performance
8. MLOps & Registry
9. Monitoring & Drift
10. Alerts & Reports *(upgraded — CSV + Printable HTML/PDF + JSON exports)*
11. Explainability *(SHAP TreeExplainer computed on active `fd001-xgboost-v2.0.0`)*
12. Settings & Audit

## Build Footprint (`npm run build`)
- `dist/index.html`: `0.54 kB` (`gzip: 0.36 kB`)
- `dist/assets/index-ldHDaL-F.css`: `20.67 kB` (`gzip: 4.21 kB`)
- `dist/assets/index-DlDretQQ.js`: `636.30 kB` (`gzip: 175.00 kB`)
