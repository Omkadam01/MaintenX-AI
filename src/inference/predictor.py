"""
MaintenX AI — Production Model Serving Predictor.

Loads the active trained model artifact, fitted `TabularFeaturePipeline`,
optional Task B failure-risk classifier, conformal interval width, and drift
reference statistics. Never generates placeholder/fake predictions when model
artifacts are missing.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from src.data.loader import OP_SETTING_COLS, SENSOR_COLS
from src.features.engineering import TabularFeaturePipeline
from src.features.engineering_fast import transform_dataframe_fast


class ModelUnavailableError(RuntimeError):
    """Raised when no trained model artifact is available for serving."""


class MaintenXPredictor:
    def __init__(self, registry_dir: Path = Path("models/registry"), default_subset: str = "FD001") -> None:
        self.registry_dir = registry_dir
        self.default_subset = default_subset
        self.metadata: Optional[Dict[str, Any]] = None
        self.model: Any = None
        self.risk_model: Any = None
        self.pipeline: Optional[TabularFeaturePipeline] = None
        self.drift_reference: Optional[Dict[str, Any]] = None
        self.loaded_at_utc: Optional[str] = None
        self.load_error: Optional[str] = None
        self.load_active()

    def load_active(self) -> bool:
        index_path = self.registry_dir / "registry_index.json"
        if not index_path.exists():
            self.load_error = f"Model registry index not found at {index_path}"
            return False

        try:
            reg = json.loads(index_path.read_text(encoding="utf-8"))
            active_ver = reg.get("active_version")
            if not active_ver:
                self.load_error = "No active_version configured in model registry."
                return False

            entry = next((m for m in reg.get("models", []) if m["version"] == active_ver), None)
            if not entry:
                self.load_error = f"Active version '{active_ver}' missing from registry entries."
                return False

            meta_path = Path(entry["metadata_path"])
            if not meta_path.exists():
                self.load_error = f"Metadata file missing at {meta_path}"
                return False

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.model = joblib.load(meta["model_artifact_path"])
            self.pipeline = joblib.load(meta["pipeline_artifact_path"])
            risk_path = Path(meta.get("risk_classifier_path", ""))
            self.risk_model = joblib.load(risk_path) if risk_path.exists() else None
            ref_path = Path(meta.get("drift_reference_path", ""))
            self.drift_reference = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else None
            self.metadata = meta
            self.loaded_at_utc = datetime.now(timezone.utc).isoformat()
            self.load_error = None
            return True
        except Exception as exc:
            self.load_error = f"Failed to load active model artifacts: {exc}"
            self.model = None
            self.pipeline = None
            return False

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.pipeline is not None and self.metadata is not None

    def _validate_records(self, records: List[Dict[str, Any]]) -> pd.DataFrame:
        if not records:
            raise ValueError("Input records list cannot be empty.")
        df = pd.DataFrame(records)
        required = ["unit_nr", "cycle"] + OP_SETTING_COLS + SENSOR_COLS
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required sensor/index columns: {missing}")

        for c in OP_SETTING_COLS + SENSOR_COLS + ["cycle"]:
            df[c] = pd.to_numeric(df[c], errors="raise")
            if not np.isfinite(df[c].to_numpy(dtype=np.float64)).all():
                raise ValueError(f"Non-finite (NaN/Inf) value detected in column '{c}'.")
        df["unit_nr"] = pd.to_numeric(df["unit_nr"], errors="raise").astype(int)
        df["cycle"] = df["cycle"].astype(int)
        return df

    def _classify_health_status(self, pred_rul: float, risk_prob: Optional[float], risk_thr: float) -> tuple[str, str]:
        warning_h = float(self.metadata["warning_horizon_cycles"]) if self.metadata else 30.0
        critical_h = max(10.0, warning_h / 2.0)
        if pred_rul <= critical_h or (risk_prob is not None and risk_prob >= max(0.75, risk_thr)):
            return "critical", "Prioritize immediate borescope/maintenance inspection within current planning cycle."
        if pred_rul <= warning_h or (risk_prob is not None and risk_prob >= risk_thr):
            return "warning", "Schedule targeted condition monitoring and plan preventive maintenance window."
        return "healthy", "Continue standard cycle monitoring."

    def predict_records(self, records: List[Dict[str, Any]], return_last_per_unit: bool = False) -> List[Dict[str, Any]]:
        if not self.is_ready or self.metadata is None or self.pipeline is None:
            raise ModelUnavailableError(self.load_error or "No active model loaded.")

        t0 = time.perf_counter()
        df = self._validate_records(records)
        # Sort stably to match transform_dataframe_fast row ordering exactly
        feat_df = df.sort_values(["unit_nr", "cycle"], kind="mergesort").reset_index(drop=True)
        X = transform_dataframe_fast(self.pipeline, feat_df, scale=True)

        if return_last_per_unit:
            idx_last = feat_df.groupby("unit_nr", sort=True)["cycle"].idxmax().to_numpy()
            mask = np.isin(np.arange(len(feat_df)), idx_last)
            X = X[mask]
            feat_df = feat_df.loc[mask].reset_index(drop=True)

        rul_cap = float(self.metadata["rul_cap"])
        half_w = float(self.metadata.get("conformal_half_width_cycles", 0.0))
        risk_thr = float(self.metadata.get("risk_threshold", 0.5))

        preds = np.clip(self.model.predict(X), 0.0, rul_cap)
        risk_probs = self.risk_model.predict_proba(X)[:, 1] if self.risk_model is not None else None
        infer_ms = (time.perf_counter() - t0) * 1000.0
        ts = datetime.now(timezone.utc).isoformat()

        results: List[Dict[str, Any]] = []
        for i in range(len(preds)):
            pr = float(preds[i])
            rp = float(risk_probs[i]) if risk_probs is not None else None
            status, rec = self._classify_health_status(pr, rp, risk_thr)
            results.append(
                {
                    "unit_nr": int(feat_df.iloc[i]["unit_nr"]),
                    "cycle": int(feat_df.iloc[i]["cycle"]),
                    "predicted_rul_cycles": round(pr, 2),
                    "conformal_lower_cycles": round(max(0.0, pr - half_w), 2),
                    "conformal_upper_cycles": round(pr + half_w, 2),
                    "conformal_nominal_coverage": round(1.0 - float(self.metadata.get("conformal_alpha", 0.10)), 2),
                    "failure_risk_score": round(rp, 4) if rp is not None else None,
                    "failure_risk_horizon_cycles": int(self.metadata["warning_horizon_cycles"]),
                    "failure_risk_alert": bool(rp >= risk_thr) if rp is not None else bool(pr <= self.metadata["warning_horizon_cycles"]),
                    "risk_score_note": "Separately trained XGBoost classifier probability (validation-selected threshold) — treat as decision-support score, not guaranteed failure probability.",
                    "health_status": status,
                    "recommendation": rec,
                    "model_version": self.metadata["version"],
                    "model_algorithm": self.metadata["champion_model"],
                    "prediction_timestamp_utc": ts,
                    "batch_inference_ms": round(infer_ms, 3),
                }
            )
        return results
