"""Pydantic v2 request and response schemas with strict finite-value validation."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


class SensorObservationInput(BaseModel):
    unit_nr: int = Field(..., ge=1, description="Engine / asset unit number")
    cycle: int = Field(..., ge=1, description="Operating cycle index (1-based)")
    op_setting_1: float
    op_setting_2: float
    op_setting_3: float
    sensor_1: float
    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_5: float
    sensor_6: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_10: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_16: float
    sensor_17: float
    sensor_18: float
    sensor_19: float
    sensor_20: float
    sensor_21: float

    @model_validator(mode="after")
    def validate_all_finite(self) -> "SensorObservationInput":
        for name, val in self.model_dump().items():
            if name in ("unit_nr", "cycle"):
                continue
            if not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"Field '{name}' must be a finite number.")
        return self


class PredictRULRequest(BaseModel):
    observation: SensorObservationInput
    history: Optional[List[SensorObservationInput]] = Field(
        default=None,
        description="Optional causal historical cycles for the same unit_nr to compute rolling features accurately.",
    )
    source: str = Field(default="api", max_length=32)


class BatchPredictRequest(BaseModel):
    observations: List[SensorObservationInput] = Field(..., min_length=1, max_length=500)
    return_last_per_unit: bool = False
    source: str = Field(default="batch_api", max_length=32)


class AcknowledgeAlertRequest(BaseModel):
    acknowledged_by: str = Field(..., min_length=1, max_length=128)
    note: Optional[str] = Field(default=None, max_length=500)


class CreateMaintenanceRequest(BaseModel):
    asset_id: str = Field(..., min_length=1, max_length=64)
    action_type: str = Field(..., pattern="^(inspection|preventive|corrective)$")
    priority: str = Field(default="medium", pattern="^(low|medium|high|critical)$")
    summary: str = Field(..., min_length=3, max_length=1000)
    technician: str = Field(default="Maintenance Engineer", max_length=128)
    model_version: Optional[str] = None


class DriftCheckRequest(BaseModel):
    observations: List[SensorObservationInput] = Field(..., min_length=5, max_length=500)
    ks_alpha: float = Field(default=0.01, gt=0.0, lt=0.5)
    psi_warning: float = Field(default=0.10, gt=0.0, lt=1.0)
    psi_critical: float = Field(default=0.25, gt=0.0, lt=2.0)


class PromoteModelRequest(BaseModel):
    version: str = Field(..., min_length=1, max_length=128)
    approved_by: str = Field(..., min_length=1, max_length=128)
    reason: str = Field(..., min_length=3, max_length=500)
