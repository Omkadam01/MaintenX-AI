# MaintenX AI — Cinematic Demo Film Asset Attribution Manifest

All assets used in `MaintenX-AI-Cinematic-Demo.mp4` are original, procedurally generated, public-domain, or authorized free-tier assets. Zero paid stock footage, paid APIs, copyrighted commercial music, or unauthorized voice clones were used.

| Asset Category | Item / Source | License / Provenance | Notes |
| --- | --- | --- | --- |
| **Brand Assets** | `maintenx-icon.svg`, `maintenx-icon.png`, `maintenx-logo-dark.svg` | Original work — Copyright © 2026 Om Kiran Kadam (MIT repository) | Sourced locally from `maintenx-ai/docs/assets/` |
| **Live Application Screen Recordings** | 6 genuine moving `1920×1080` video clips captured via Chrome DevTools Protocol (`record_cdp_clips.py`, `rerecord_replay.py`): `overview_explorer.mp4` (156 frames), `forecasting.mp4` (133 frames), `replay.mp4` (396 frames, live Engine 92 → Cycle 128/150), `ingest.mp4` (113 frames), `whatif.mp4` (176 frames), `explain_models.mp4` (188 frames) | Original software UI — MaintenX AI `v2.1.0-rc1` running locally on `http://127.0.0.1:8000` | Genuine moving screen recordings with live cursor, real clicks, live API inference (`fd001-xgboost-v2.0.0`), real-time chart streaming, slider drags, and sidebar navigation |
| **Benchmark Dataset** | NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) — FD001 | NASA Open Data / Public Research Benchmark (Saxena & Goebel, 2008) | Explicitly labeled throughout the film as simulated historical turbofan degradation data, never live industrial telemetry |
| **Motion Graphics** | Turbine/waveform opening, degradation curve, architecture data-flow rail, RMSE comparison chart, KPI counters, future roadmap, closing card | 100% original procedural rendering via Python (`Pillow`, `NumPy`) and `FFmpeg` (`render_film.py` + `render_film_live.py`) | Rendered at `1920×1080`, `30 FPS` |
| **Voice-Over Narration** | 11-scene English narration (`en-US-AndrewNeural`) | Microsoft Edge TTS neural voice via free open-source `edge-tts` package | Pronunciations tuned for `MaintenX`, `NASA C-MAPSS`, `XGBoost`, `MLflow`, `DVC`, `SHAP`, `RUL`, `FastAPI` |
| **Background Music** | Original stereo ambient industrial-tech composition (Dm9 → Bbmaj7 → Gm9 → Asus4 pad, 55 Hz sub drone, 90 BPM soft pulse, filtered air texture) | 100% original procedural audio synthesis via `NumPy`/`SciPy` (`generate_audio.py`) | Zero third-party music samples |
| **Sound Effects** | Subtle transition harmonic pings (`587.33 Hz` + `880 Hz` exponential decay) | 100% original procedural audio synthesis (`generate_audio.py`) | Mixed under ducked voice-over |
| **Audio Mastering & Encoding** | `loudnorm=I=-15:TP=-1.5:LRA=11`, `libx264` (`yuv420p`, CRF 19), `aac` 192 kbps, embedded `mov_text` SRT | `FFmpeg 9.0.2` (bundled via `imageio-ffmpeg`) | Local encoding only; nothing uploaded externally |
| **Subtitles** | `MaintenX-AI-Subtitles.srt` + embedded English track | Generated directly from the final narration script and measured segment durations | Matches final narration timeline |

## Publication & Distribution Status

- All video files, production scripts, audio tracks, and live recordings are stored **locally only** in `C:\Users\Admin\.gemini\antigravity\scratch\maintenx-ai-video\`.
- **Nothing** has been committed, pushed, uploaded, or published to GitHub, YouTube, LinkedIn, Google Drive, or any external service.
