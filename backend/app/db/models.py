"""Relational database schema for MaintenX AI."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class AssetRecord(Base):
    __tablename__ = "assets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    asset_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    subset: Mapped[str] = mapped_column(String(16), index=True, nullable=False, default="FD001")
    unit_nr: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    asset_type: Mapped[str] = mapped_column(String(64), nullable=False, default="Turbofan Engine (C-MAPSS Sim)")
    latest_cycle: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latest_rul_pred: Mapped[float | None] = mapped_column(Float, nullable=True)
    conformal_lower: Mapped[float | None] = mapped_column(Float, nullable=True)
    conformal_upper: Mapped[float | None] = mapped_column(Float, nullable=True)
    latest_risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    health_status: Mapped[str] = mapped_column(String(24), index=True, nullable=False, default="unknown")
    model_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    is_simulated_source: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class PredictionAudit(Base):
    __tablename__ = "prediction_audits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    asset_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    subset: Mapped[str] = mapped_column(String(16), nullable=False, default="FD001")
    unit_nr: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    cycle: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_rul: Mapped[float] = mapped_column(Float, nullable=False)
    conformal_lower: Mapped[float] = mapped_column(Float, nullable=False)
    conformal_upper: Mapped[float] = mapped_column(Float, nullable=False)
    failure_risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    health_status: Mapped[str] = mapped_column(String(24), nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    inference_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="api")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)

    __table_args__ = (Index("ix_pred_asset_cycle", "asset_id", "cycle"),)


class AlertRecord(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    asset_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    severity: Mapped[str] = mapped_column(String(24), index=True, nullable=False)  # warning | critical
    predicted_rul: Mapped[float] = mapped_column(Float, nullable=False)
    risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(String(24), index=True, nullable=False, default="open")  # open | acknowledged | resolved
    acknowledged_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class MaintenanceRecord(Base):
    __tablename__ = "maintenance_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    asset_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    action_type: Mapped[str] = mapped_column(String(64), nullable=False)  # inspection | preventive | corrective
    priority: Mapped[str] = mapped_column(String(24), nullable=False, default="medium")
    status: Mapped[str] = mapped_column(String(24), index=True, nullable=False, default="scheduled")
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    technician: Mapped[str] = mapped_column(String(128), nullable=False, default="Unassigned")
    model_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class AuditEvent(Base):
    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    actor: Mapped[str] = mapped_column(String(128), nullable=False, default="system")
    details: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
