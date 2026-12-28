"""
MaintenX AI — FastAPI Backend Service.

Serves real trained RUL & failure-risk models, manages assets/alerts/maintenance
in SQLAlchemy (SQLite dev / PostgreSQL prod), provides historical C-MAPSS
sensor replay (clearly labeled as Simulation / Historical Dataset Replay),
statistical drift monitoring, Prometheus metrics, and audit logging.
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import csv
import html
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.database import Base, SessionLocal, engine, get_db
from backend.app.db.models import (
    AlertRecord,
    AssetRecord,
    AuditEvent,
    MaintenanceRecord,
    PredictionAudit,
)
from backend.app.schemas.api import (
    AcknowledgeAlertRequest,
    BatchPredictRequest,
    CreateMaintenanceRequest,
    DriftCheckRequest,
    PredictRULRequest,
    PromoteModelRequest,
)
from backend.app.services.csv_ingest import REQUIRED_COLUMNS, validate_csv_payload
from src.data.loader import OP_SETTING_COLS, SENSOR_COLS, SENSOR_METADATA, load_cmapss_raw_table
from src.inference.predictor import MaintenXPredictor, ModelUnavailableError
from src.monitoring.drift import evaluate_input_drift

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
logger = logging.getLogger("maintenx.api")

# Prometheus Metrics
REQ_COUNT = Counter("maintenx_http_requests_total", "Total HTTP requests", ["method", "path", "status"])
PRED_COUNT = Counter("maintenx_predictions_total", "Total RUL predictions served", ["model_version", "health_status"])
INFER_ERRORS = Counter("maintenx_inference_errors_total", "Total inference errors")
VALIDATION_ERRORS = Counter("maintenx_validation_errors_total", "Total input validation failures")
INFER_LATENCY = Histogram("maintenx_inference_latency_ms", "Inference latency in milliseconds", buckets=(1, 5, 10, 25, 50, 100, 250, 500, 1000))
MODEL_READY = Gauge("maintenx_model_ready", "1 if active trained model artifact is loaded, else 0")

predictor = MaintenXPredictor(registry_dir=settings.registry_dir, default_subset=settings.primary_subset)

# Cached historical test table for replay/explorer (RUL targets intentionally NEVER loaded here!)
_REPLAY_CACHE: Dict[str, pd.DataFrame] = {}


def _get_replay_df(subset: str = "FD001") -> pd.DataFrame:
    if subset in _REPLAY_CACHE:
        return _REPLAY_CACHE[subset]
    test_path = settings.raw_data_dir / f"test_{subset}.txt"
    if not test_path.exists():
        raise FileNotFoundError(f"Historical replay dataset not found: {test_path}")
    df = load_cmapss_raw_table(test_path)
    _REPLAY_CACHE[subset] = df
    return df


def _seed_fleet_if_empty(db: Session) -> None:
    """Populate AssetRecord rows from official test trajectories (no RUL labels leaked!)."""
    if db.query(AssetRecord).count() > 0:
        return
    try:
        test_df = _get_replay_df(settings.primary_subset)
    except FileNotFoundError:
        logger.warning("Skipping initial asset seeding: raw C-MAPSS test file not found.")
        return

    # If predictor is ready, score the last available cycle of the first 25 test engines
    # to populate honest initial model-predicted states in the DB.
    units = sorted(test_df["unit_nr"].unique().tolist())
    pred_map: Dict[int, Dict[str, Any]] = {}
    if predictor.is_ready:
        try:
            sub_df = test_df[test_df["unit_nr"].isin(units[:100])]
            records = sub_df.to_dict(orient="records")
            preds = predictor.predict_records(records, return_last_per_unit=True)
            pred_map = {p["unit_nr"]: p for p in preds}
        except Exception as exc:
            logger.warning("Initial batch prediction seed skipped: %s", exc)

    for u in units:
        u_df = test_df[test_df["unit_nr"] == u]
        last_cycle = int(u_df["cycle"].max())
        p = pred_map.get(u)
        asset_id = f"{settings.primary_subset}-E{u:03d}"
        db.add(
            AssetRecord(
                asset_id=asset_id,
                subset=settings.primary_subset,
                unit_nr=u,
                asset_type="Turbofan Engine (NASA C-MAPSS Simulation)",
                latest_cycle=last_cycle,
                latest_rul_pred=p["predicted_rul_cycles"] if p else None,
                conformal_lower=p["conformal_lower_cycles"] if p else None,
                conformal_upper=p["conformal_upper_cycles"] if p else None,
                latest_risk_score=p["failure_risk_score"] if p else None,
                health_status=p["health_status"] if p else "unknown",
                model_version=p["model_version"] if p else None,
                is_simulated_source=True,
            )
        )
        if p and p["health_status"] in ("warning", "critical"):
            db.add(
                AlertRecord(
                    asset_id=asset_id,
                    severity=p["health_status"],
                    predicted_rul=p["predicted_rul_cycles"],
                    risk_score=p["failure_risk_score"],
                    message=f"Initial scan at cycle {last_cycle}: model estimates {p['predicted_rul_cycles']:.1f} cycles remaining. {p['recommendation']}",
                    model_version=p["model_version"],
                    status="open",
                )
            )
    db.add(
        AuditEvent(
            event_type="fleet_seeded_from_cmapss",
            actor="system",
            details=f"Initialized {len(units)} simulated assets from {settings.primary_subset} test partition (no future RUL targets loaded).",
        )
    )
    db.commit()


def _verify_optional_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing X-API-Key header.")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    predictor.load_active()
    MODEL_READY.set(1 if predictor.is_ready else 0)
    with SessionLocal() as db:
        _seed_fleet_if_empty(db)
    logger.info("MaintenX AI started | model_ready=%s | version=%s", predictor.is_ready, predictor.metadata["version"] if predictor.metadata else None)
    yield


app = FastAPI(
    title=settings.app_title,
    version=settings.version,
    description=(
        "Engineering decision-support API for multivariate sensor Remaining Useful Life (RUL) "
        "estimation, failure-risk scoring, drift monitoring, and maintenance workflow tracking. "
        "NOT a certified industrial control system."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)


_RATE_BUCKETS: Dict[str, Deque[float]] = defaultdict(deque)


@app.middleware("http")
async def security_and_metrics_middleware(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > settings.max_request_bytes:
        return JSONResponse(status_code=413, content={"detail": "Request payload exceeds maximum allowed size."})

    # Bounded sliding-window rate limiter on API endpoints
    if request.url.path.startswith("/api/"):
        client_ip = (request.client.host if request.client else "unknown")
        now = time.monotonic()
        bucket = _RATE_BUCKETS[client_ip]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= settings.rate_limit_rpm:
            return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded. Please retry shortly."})
        bucket.append(now)

    response = await call_next(request)
    REQ_COUNT.labels(method=request.method, path=request.url.path, status=str(response.status_code)).inc()
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    VALIDATION_ERRORS.inc()
    return JSONResponse(status_code=422, content={"detail": "Input validation failed.", "errors": exc.errors()})


# ---------------------------------------------------------------------------
# Health, Readiness & Prometheus Metrics
# ---------------------------------------------------------------------------

@app.get("/health", tags=["system"])
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.version,
        "environment": settings.environment,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/ready", tags=["system"])
def ready() -> Dict[str, Any]:
    MODEL_READY.set(1 if predictor.is_ready else 0)
    if not predictor.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model artifact not ready: {predictor.load_error}",
        )
    return {
        "status": "ready",
        "model_version": predictor.metadata["version"],
        "algorithm": predictor.metadata["champion_model"],
        "loaded_at_utc": predictor.loaded_at_utc,
    }


@app.get("/metrics", tags=["monitoring"])
def prometheus_metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------------------
# Assets & Historical Replay
# ---------------------------------------------------------------------------

@app.get("/api/v1/assets", tags=["assets"])
def list_assets(
    health_status: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    q = select(AssetRecord).order_by(AssetRecord.unit_nr.asc()).limit(limit)
    if health_status:
        q = select(AssetRecord).where(AssetRecord.health_status == health_status).order_by(AssetRecord.unit_nr.asc()).limit(limit)
    rows = db.execute(q).scalars().all()
    summary = {
        "total": db.query(AssetRecord).count(),
        "healthy": db.query(AssetRecord).filter(AssetRecord.health_status == "healthy").count(),
        "warning": db.query(AssetRecord).filter(AssetRecord.health_status == "warning").count(),
        "critical": db.query(AssetRecord).filter(AssetRecord.health_status == "critical").count(),
        "unknown": db.query(AssetRecord).filter(AssetRecord.health_status == "unknown").count(),
    }
    return {
        "data_label": "Simulation / Historical NASA C-MAPSS Dataset",
        "summary": summary,
        "assets": [
            {
                "asset_id": r.asset_id,
                "subset": r.subset,
                "unit_nr": r.unit_nr,
                "asset_type": r.asset_type,
                "latest_cycle": r.latest_cycle,
                "latest_rul_pred": r.latest_rul_pred,
                "conformal_lower": r.conformal_lower,
                "conformal_upper": r.conformal_upper,
                "latest_risk_score": r.latest_risk_score,
                "health_status": r.health_status,
                "model_version": r.model_version,
                "is_simulated_source": r.is_simulated_source,
                "updated_at": r.updated_at.isoformat() if r.updated_at else None,
            }
            for r in rows
        ],
    }


@app.get("/api/v1/assets/{asset_id}", tags=["assets"])
def get_asset_detail(asset_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    asset = db.execute(select(AssetRecord).where(AssetRecord.asset_id == asset_id)).scalar_one_or_none()
    if not asset:
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id}' not found.")

    sensor_history: List[Dict[str, Any]] = []
    try:
        df = _get_replay_df(asset.subset)
        u_df = df[df["unit_nr"] == asset.unit_nr].sort_values("cycle")
        sensor_history = u_df.to_dict(orient="records")
    except FileNotFoundError:
        pass

    preds = db.execute(
        select(PredictionAudit)
        .where(PredictionAudit.asset_id == asset_id)
        .order_by(desc(PredictionAudit.created_at))
        .limit(50)
    ).scalars().all()

    alerts = db.execute(
        select(AlertRecord)
        .where(AlertRecord.asset_id == asset_id)
        .order_by(desc(AlertRecord.created_at))
        .limit(20)
    ).scalars().all()

    return {
        "data_label": "Simulation / Historical NASA C-MAPSS Dataset",
        "asset": {
            "asset_id": asset.asset_id,
            "subset": asset.subset,
            "unit_nr": asset.unit_nr,
            "asset_type": asset.asset_type,
            "latest_cycle": asset.latest_cycle,
            "latest_rul_pred": asset.latest_rul_pred,
            "conformal_lower": asset.conformal_lower,
            "conformal_upper": asset.conformal_upper,
            "latest_risk_score": asset.latest_risk_score,
            "health_status": asset.health_status,
            "model_version": asset.model_version,
        },
        "sensor_metadata": SENSOR_METADATA,
        "sensor_history": sensor_history,
        "recent_predictions": [
            {
                "cycle": p.cycle,
                "predicted_rul": p.predicted_rul,
                "conformal_lower": p.conformal_lower,
                "conformal_upper": p.conformal_upper,
                "failure_risk_score": p.failure_risk_score,
                "health_status": p.health_status,
                "model_version": p.model_version,
                "created_at": p.created_at.isoformat(),
            }
            for p in preds
        ],
        "alerts": [
            {
                "id": a.id,
                "severity": a.severity,
                "status": a.status,
                "message": a.message,
                "predicted_rul": a.predicted_rul,
                "created_at": a.created_at.isoformat(),
            }
            for a in alerts
        ],
    }


@app.get("/api/v1/replay/engines/{unit_nr}", tags=["replay"])
def get_replay_trajectory(
    unit_nr: int,
    subset: str = Query(default="FD001"),
    score_with_model: bool = Query(default=False),
) -> Dict[str, Any]:
    """
    Return a real C-MAPSS test engine trajectory for step-by-step replay.
    Future RUL targets are NEVER exposed here.
    """
    if subset not in {"FD001", "FD002", "FD003", "FD004"}:
        raise HTTPException(status_code=400, detail="Invalid subset. Choose FD001..FD004.")
    try:
        df = _get_replay_df(subset)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    u_df = df[df["unit_nr"] == unit_nr].sort_values("cycle")
    if u_df.empty:
        raise HTTPException(status_code=404, detail=f"Engine unit {unit_nr} not found in {subset}.")

    records = u_df.to_dict(orient="records")
    predictions: Optional[List[Dict[str, Any]]] = None
    if score_with_model:
        if not predictor.is_ready:
            raise HTTPException(status_code=503, detail=predictor.load_error or "Model unavailable.")
        predictions = predictor.predict_records(records, return_last_per_unit=False)

    return {
        "data_label": "Simulation / Historical Dataset Replay (NASA C-MAPSS Test Trajectory — No Future RUL Target Exposed)",
        "subset": subset,
        "unit_nr": unit_nr,
        "n_cycles": len(records),
        "observations": records,
        "predictions": predictions,
    }


# ---------------------------------------------------------------------------
# Predictions (Real Model Serving)
# ---------------------------------------------------------------------------

def _persist_predictions(db: Session, preds: List[Dict[str, Any]], source: str) -> None:
    subset = predictor.metadata["subset"] if predictor.metadata else settings.primary_subset
    for p in preds:
        asset_id = f"{subset}-E{p['unit_nr']:03d}"
        db.add(
            PredictionAudit(
                asset_id=asset_id,
                subset=subset,
                unit_nr=p["unit_nr"],
                cycle=p["cycle"],
                predicted_rul=p["predicted_rul_cycles"],
                conformal_lower=p["conformal_lower_cycles"],
                conformal_upper=p["conformal_upper_cycles"],
                failure_risk_score=p["failure_risk_score"],
                health_status=p["health_status"],
                model_version=p["model_version"],
                inference_ms=p["batch_inference_ms"],
                source=source,
            )
        )
        PRED_COUNT.labels(model_version=p["model_version"], health_status=p["health_status"]).inc()
    db.commit()


@app.post("/api/v1/predict/rul", tags=["inference"])
def predict_rul(payload: PredictRULRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    if not predictor.is_ready:
        INFER_ERRORS.inc()
        raise HTTPException(status_code=503, detail=predictor.load_error or "Active model artifact unavailable.")

    records: List[Dict[str, Any]] = []
    if payload.history:
        for h in payload.history:
            if h.unit_nr != payload.observation.unit_nr:
                raise HTTPException(status_code=422, detail="All history entries must share the same unit_nr as observation.")
            records.append(h.model_dump())
    records.append(payload.observation.model_dump())

    try:
        preds = predictor.predict_records(records, return_last_per_unit=True)
        INFER_LATENCY.observe(preds[0]["batch_inference_ms"])
        _persist_predictions(db, preds, source=payload.source)
        return preds[0]
    except ModelUnavailableError as exc:
        INFER_ERRORS.inc()
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        VALIDATION_ERRORS.inc()
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/v1/predict/batch", tags=["inference"])
def predict_batch(payload: BatchPredictRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    if not predictor.is_ready:
        INFER_ERRORS.inc()
        raise HTTPException(status_code=503, detail=predictor.load_error or "Active model artifact unavailable.")
    if len(payload.observations) > settings.max_batch_size:
        raise HTTPException(status_code=413, detail=f"Batch exceeds max_batch_size={settings.max_batch_size}.")
    try:
        preds = predictor.predict_records(
            [o.model_dump() for o in payload.observations],
            return_last_per_unit=payload.return_last_per_unit,
        )
        if preds:
            INFER_LATENCY.observe(preds[0]["batch_inference_ms"])
        _persist_predictions(db, preds, source=payload.source)
        return {"count": len(preds), "predictions": preds}
    except ValueError as exc:
        VALIDATION_ERRORS.inc()
        raise HTTPException(status_code=422, detail=str(exc))


# ---------------------------------------------------------------------------
# Model Registry & Lifecycle
# ---------------------------------------------------------------------------

@app.get("/api/v1/models", tags=["models"])
def list_models() -> Dict[str, Any]:
    index_path = settings.registry_dir / "registry_index.json"
    if not index_path.exists():
        return {"active_version": None, "models": [], "phase2_experiment": None, "temporal_results": None, "experiment_comparison": None}
    reg = json.loads(index_path.read_text(encoding="utf-8"))
    eval_dir = settings.artifacts_dir / "evaluation"
    p2_path = eval_dir / f"phase2_results_{settings.primary_subset}.json"
    tmp_path = eval_dir / f"temporal_results_{settings.primary_subset}.json"
    exp_path = eval_dir / f"experiment_results_{settings.primary_subset}.json"
    return {
        "active_version": reg.get("active_version"),
        "demo_mode": settings.demo_mode,
        "models": reg.get("models", []),
        "phase2_experiment": json.loads(p2_path.read_text(encoding="utf-8")) if p2_path.exists() else None,
        "temporal_results": json.loads(tmp_path.read_text(encoding="utf-8")) if tmp_path.exists() else None,
        "experiment_comparison": json.loads(exp_path.read_text(encoding="utf-8")) if exp_path.exists() else None,
        "test_reuse_disclosure": (
            "The official NASA C-MAPSS FD001 test partition (100 engines) was previously observed in Phase 1. "
            "All Phase 2/3 FD001 test metrics are historical benchmark comparisons, not a newly unseen blind test set."
        ),
    }


@app.get("/api/v1/models/active", tags=["models"])
def get_active_model() -> Dict[str, Any]:
    if not predictor.is_ready or not predictor.metadata:
        raise HTTPException(status_code=503, detail=predictor.load_error or "No active model loaded.")
    return {
        "loaded_at_utc": predictor.loaded_at_utc,
        "metadata": predictor.metadata,
    }


@app.post("/api/v1/models/promote", tags=["models"], dependencies=[Depends(_verify_optional_api_key)])
def promote_model(req: PromoteModelRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    if settings.demo_mode:
        raise HTTPException(status_code=403, detail="Model promotion is disabled in read-only demo mode (MAINTENX_DEMO_MODE=true).")
    index_path = settings.registry_dir / "registry_index.json"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Model registry index not found.")
    reg = json.loads(index_path.read_text(encoding="utf-8"))
    target = next((m for m in reg.get("models", []) if m["version"] == req.version), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"Model version '{req.version}' not found in registry.")

    prev = reg.get("active_version")
    reg["active_version"] = req.version
    for m in reg["models"]:
        m["status"] = "active" if m["version"] == req.version else "candidate"
        if m["version"] == req.version:
            m["human_approved"] = True
            m["approved_by"] = req.approved_by
    index_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")

    ok = predictor.load_active()
    MODEL_READY.set(1 if ok else 0)
    db.add(
        AuditEvent(
            event_type="model_promoted",
            actor=req.approved_by,
            details=f"Promoted {req.version} (previous={prev}). Reason: {req.reason}",
        )
    )
    db.commit()
    return {"status": "promoted", "previous_version": prev, "active_version": req.version, "reloaded": ok}


# ---------------------------------------------------------------------------
# Monitoring & Data Drift
# ---------------------------------------------------------------------------

@app.get("/api/v1/monitoring", tags=["monitoring"])
def get_monitoring_summary(db: Session = Depends(get_db)) -> Dict[str, Any]:
    total_preds = db.query(PredictionAudit).count()
    recent_preds = db.execute(select(PredictionAudit).order_by(desc(PredictionAudit.created_at)).limit(100)).scalars().all()
    latencies = [p.inference_ms for p in recent_preds if p.inference_ms is not None]
    rul_vals = [p.predicted_rul for p in recent_preds]

    drift_demo_path = settings.artifacts_dir / "evaluation" / "drift_test_report.json"
    drift_demo = json.loads(drift_demo_path.read_text(encoding="utf-8")) if drift_demo_path.exists() else None
    drift_cal_path = settings.artifacts_dir / "evaluation" / "phase2_drift_calibration.json"
    drift_cal = json.loads(drift_cal_path.read_text(encoding="utf-8")) if drift_cal_path.exists() else None

    bench_p4_path = settings.benchmarks_dir / "phase4_performance_report.json"
    bench_p4 = json.loads(bench_p4_path.read_text(encoding="utf-8")) if bench_p4_path.exists() else None
    bench_p3_path = settings.benchmarks_dir / f"inference_benchmark_phase3_{settings.primary_subset}.json"
    bench_p3 = json.loads(bench_p3_path.read_text(encoding="utf-8")) if bench_p3_path.exists() else None
    bench_path = settings.benchmarks_dir / f"inference_benchmark_{settings.primary_subset}.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else None

    return {
        "model_ready": predictor.is_ready,
        "active_model_version": predictor.metadata["version"] if predictor.metadata else None,
        "active_model_algorithm": predictor.metadata["champion_model"] if predictor.metadata else None,
        "environment": settings.environment,
        "total_predictions_logged": total_preds,
        "recent_latency_ms": {
            "median": round(float(np.median(latencies)), 3) if latencies else None,
            "p95": round(float(np.percentile(latencies, 95)), 3) if latencies else None,
            "sample_count": len(latencies),
            "note": "Small runtime sample counts are observational only, not statistically significant cloud median/P95 SLAs.",
        },
        "prediction_distribution_recent": {
            "mean_rul": round(float(np.mean(rul_vals)), 2) if rul_vals else None,
            "std_rul": round(float(np.std(rul_vals)), 2) if rul_vals else None,
            "min_rul": round(float(np.min(rul_vals)), 2) if rul_vals else None,
            "max_rul": round(float(np.max(rul_vals)), 2) if rul_vals else None,
        },
        "phase4_benchmark_local": bench_p4,
        "phase3_xgb_benchmark_local": bench_p3,
        "historical_mlp_benchmark_local": bench,
        "drift_calibration_report": drift_cal,
        "drift_verification_report": drift_demo,
        "inference_benchmark": bench,
        "distinction_note": (
            "Monitoring strictly separates (1) local hardware benchmarks, (2) live runtime telemetry, "
            "(3) simulated drift tests, and (4) confirmed model performance degradation (requires ground-truth labels)."
        ),
    }


@app.post("/api/v1/monitoring/drift-check", tags=["monitoring"])
def run_drift_check(req: DriftCheckRequest) -> Dict[str, Any]:
    if not predictor.drift_reference:
        raise HTTPException(status_code=503, detail="Drift reference statistics unavailable.")
    df = pd.DataFrame([o.model_dump() for o in req.observations])
    cur_samples = {c: df[c].to_numpy(dtype=float).tolist() for c in (OP_SETTING_COLS + SENSOR_COLS) if c in df.columns}
    return evaluate_input_drift(
        reference_samples=predictor.drift_reference["sample_values"],
        current_samples=cur_samples,
        ks_alpha=req.ks_alpha,
        psi_warning=req.psi_warning,
        psi_critical=req.psi_critical,
    )


# ---------------------------------------------------------------------------
# Alerts, Maintenance, Explainability, Reports & Audit
# ---------------------------------------------------------------------------

@app.get("/api/v1/alerts", tags=["alerts"])
def list_alerts(status_filter: Optional[str] = Query(default=None, alias="status"), db: Session = Depends(get_db)) -> Dict[str, Any]:
    q = select(AlertRecord).order_by(desc(AlertRecord.created_at)).limit(200)
    if status_filter:
        q = select(AlertRecord).where(AlertRecord.status == status_filter).order_by(desc(AlertRecord.created_at)).limit(200)
    rows = db.execute(q).scalars().all()
    return {
        "count": len(rows),
        "alerts": [
            {
                "id": a.id,
                "asset_id": a.asset_id,
                "severity": a.severity,
                "predicted_rul": a.predicted_rul,
                "risk_score": a.risk_score,
                "message": a.message,
                "model_version": a.model_version,
                "status": a.status,
                "acknowledged_by": a.acknowledged_by,
                "acknowledged_at": a.acknowledged_at.isoformat() if a.acknowledged_at else None,
                "created_at": a.created_at.isoformat(),
            }
            for a in rows
        ],
    }


@app.post("/api/v1/alerts/{alert_id}/acknowledge", tags=["alerts"], dependencies=[Depends(_verify_optional_api_key)])
def acknowledge_alert(alert_id: int, req: AcknowledgeAlertRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    if settings.demo_mode:
        raise HTTPException(status_code=403, detail="Alert acknowledgment is disabled in read-only public demo mode (MAINTENX_DEMO_MODE=true).")
    alert = db.execute(select(AlertRecord).where(AlertRecord.id == alert_id)).scalar_one_or_none()
    if not alert:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found.")
    alert.status = "acknowledged"
    alert.acknowledged_by = req.acknowledged_by
    alert.acknowledged_at = datetime.now(timezone.utc)
    db.add(
        AuditEvent(
            event_type="alert_acknowledged",
            actor=req.acknowledged_by,
            details=f"Alert #{alert_id} for {alert.asset_id} acknowledged. Note: {req.note or 'none'}",
        )
    )
    db.commit()
    return {"id": alert.id, "status": alert.status, "acknowledged_by": alert.acknowledged_by}


@app.get("/api/v1/maintenance", tags=["maintenance"])
def list_maintenance(db: Session = Depends(get_db)) -> Dict[str, Any]:
    rows = db.execute(select(MaintenanceRecord).order_by(desc(MaintenanceRecord.created_at)).limit(200)).scalars().all()
    return {
        "count": len(rows),
        "records": [
            {
                "id": m.id,
                "asset_id": m.asset_id,
                "action_type": m.action_type,
                "priority": m.priority,
                "status": m.status,
                "summary": m.summary,
                "technician": m.technician,
                "model_version": m.model_version,
                "created_at": m.created_at.isoformat(),
            }
            for m in rows
        ],
    }


@app.post("/api/v1/maintenance", tags=["maintenance"], dependencies=[Depends(_verify_optional_api_key)])
def create_maintenance(req: CreateMaintenanceRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    if settings.demo_mode:
        raise HTTPException(status_code=403, detail="Creating persistent maintenance records is disabled in read-only public demo mode (MAINTENX_DEMO_MODE=true).")
    rec = MaintenanceRecord(
        asset_id=req.asset_id,
        action_type=req.action_type,
        priority=req.priority,
        summary=req.summary,
        technician=req.technician,
        model_version=req.model_version or (predictor.metadata["version"] if predictor.metadata else None),
    )
    db.add(rec)
    db.add(
        AuditEvent(
            event_type="maintenance_created",
            actor=req.technician,
            details=f"Created {req.priority} {req.action_type} work item for {req.asset_id}: {req.summary[:120]}",
        )
    )
    db.commit()
    db.refresh(rec)
    return {
        "id": rec.id,
        "asset_id": rec.asset_id,
        "action_type": rec.action_type,
        "priority": rec.priority,
        "status": rec.status,
        "summary": rec.summary,
        "technician": rec.technician,
        "created_at": rec.created_at.isoformat(),
    }


@app.get("/api/v1/explainability", tags=["explainability"])
def get_explainability(subset: str = Query(default="FD001")) -> Dict[str, Any]:
    p = settings.artifacts_dir / "explainability" / f"explainability_{subset}.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Explainability artifact not found for {subset}.")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/api/v1/reports", tags=["reports"])
def get_reports(db: Session = Depends(get_db)) -> Dict[str, Any]:
    eda_path = settings.artifacts_dir / "eda" / f"audit_{settings.primary_subset}.json"
    exp_path = settings.artifacts_dir / "evaluation" / f"experiment_results_{settings.primary_subset}.json"
    prov_path = Path("data/manifests/dataset_provenance.json")
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_provenance": json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else None,
        "eda_audit": json.loads(eda_path.read_text(encoding="utf-8")) if eda_path.exists() else None,
        "experiment_summary": json.loads(exp_path.read_text(encoding="utf-8")) if exp_path.exists() else None,
        "open_alerts_count": db.query(AlertRecord).filter(AlertRecord.status == "open").count(),
        "maintenance_records_count": db.query(MaintenanceRecord).count(),
    }


@app.get("/api/v1/audit", tags=["audit"])
def list_audit_events(limit: int = Query(default=100, ge=1, le=500), db: Session = Depends(get_db)) -> Dict[str, Any]:
    rows = db.execute(select(AuditEvent).order_by(desc(AuditEvent.created_at)).limit(limit)).scalars().all()
    return {
        "events": [
            {
                "id": e.id,
                "event_type": e.event_type,
                "actor": e.actor,
                "details": e.details,
                "created_at": e.created_at.isoformat(),
            }
            for e in rows
        ]
    }


# ---------------------------------------------------------------------------
# System Info, CSV Ingestion & Validation, Exportable Reports, Static SPA
# ---------------------------------------------------------------------------

@app.get("/api/v1/system/info", tags=["system"])
def system_info() -> Dict[str, Any]:
    return {
        "service": settings.app_name,
        "version": settings.version,
        "environment": settings.environment,
        "demo_mode": settings.demo_mode,
        "active_model_version": predictor.metadata["version"] if predictor.metadata else None,
        "active_model_algorithm": predictor.metadata["champion_model"] if predictor.metadata else None,
        "validated_scope": "NASA C-MAPSS FD001 turbofan degradation simulation ONLY",
        "data_label": "Simulation / Historical Dataset Replay",
        "offline_research_leader": "gru_seq (Kaggle T4 GPU, sel_val RMSE 13.82, historical FD001 test RMSE 14.08 cap / 15.23 uncap)",
        "future_asset_classes_planned": ["Electric motors", "Industrial pumps", "Compressors", "CNC machines", "Conveyors", "Wind turbines"],
        "rate_limit_rpm": settings.rate_limit_rpm,
        "max_batch_size": settings.max_batch_size,
    }


@app.get("/api/v1/ingest/sample-csv", tags=["ingest"])
def download_sample_csv() -> Response:
    """Return a real 30-row NASA C-MAPSS FD001 test trajectory sample CSV (no RUL target)."""
    try:
        df = _get_replay_df(settings.primary_subset)
        sample = df[df["unit_nr"] == 1].head(30)[REQUIRED_COLUMNS]
        buf = io.StringIO()
        sample.to_csv(buf, index=False)
        return PlainTextResponse(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="maintenx_cmapss_fd001_sample.csv"'},
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/v1/ingest/validate", tags=["ingest"])
def validate_ingested_csv(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    """
    Validate user-supplied CSV text purely in memory (zero persistence/sharing).
    Optionally runs inference ONLY when schema is strictly compatible with C-MAPSS FD001.
    """
    csv_text = payload.get("csv_text", "")
    run_inference = bool(payload.get("run_inference", False))
    if not isinstance(csv_text, str):
        raise HTTPException(status_code=422, detail="'csv_text' must be a string.")

    result = validate_csv_payload(csv_text, max_bytes=settings.max_upload_bytes)
    predictions: List[Dict[str, Any]] = []
    if run_inference and result["compatible"]:
        if not predictor.is_ready:
            raise HTTPException(status_code=503, detail=predictor.load_error or "Active model unavailable.")
        predictions = predictor.predict_records(result["records"], return_last_per_unit=True)
    # Never echo back full parsed record array unnecessarily
    result.pop("records", None)
    result["predictions"] = predictions
    result["model_version"] = predictor.metadata["version"] if (predictions and predictor.metadata) else None
    result["persisted"] = False
    return result


@app.get("/api/v1/reports/fleet.csv", tags=["reports"])
def export_fleet_csv(db: Session = Depends(get_db)) -> Response:
    rows = db.execute(select(AssetRecord).order_by(AssetRecord.unit_nr.asc())).scalars().all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "asset_id", "subset", "health_status", "latest_cycle",
        "predicted_rul_cycles", "conformal_lower_cycles", "conformal_upper_cycles",
        "failure_risk_score", "model_version", "source_label", "exported_utc",
    ])
    ts = datetime.now(timezone.utc).isoformat()
    for r in rows:
        writer.writerow([
            r.asset_id, r.subset, r.health_status, r.latest_cycle,
            r.latest_rul_pred, r.conformal_lower, r.conformal_upper,
            r.latest_risk_score, r.model_version, "NASA C-MAPSS Simulation (Historical)", ts,
        ])
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="maintenx_fleet_priority_report.csv"'},
    )


@app.get("/api/v1/reports/fleet.html", tags=["reports"])
def export_fleet_html(db: Session = Depends(get_db)) -> HTMLResponse:
    rows = db.execute(select(AssetRecord).order_by(AssetRecord.latest_rul_pred.asc().nullslast())).scalars().all()
    ts = datetime.now(timezone.utc).isoformat()
    ver = html.escape(predictor.metadata["version"] if predictor.metadata else "unavailable")
    trs = "\n".join(
        f"<tr><td>{html.escape(r.asset_id)}</td><td>{html.escape(r.health_status)}</td>"
        f"<td>{r.latest_cycle}</td><td>{r.latest_rul_pred if r.latest_rul_pred is not None else '—'}</td>"
        f"<td>{r.conformal_lower if r.conformal_lower is not None else '—'} – {r.conformal_upper if r.conformal_upper is not None else '—'}</td>"
        f"<td>{f'{r.latest_risk_score*100:.1f}%' if r.latest_risk_score is not None else '—'}</td></tr>"
        for r in rows[:50]
    )
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>MaintenX AI Fleet Report</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem;color:#0f172a}}table{{width:100%;border-collapse:collapse;font-size:12px}}
th,td{{border-bottom:1px solid #cbd5e1;padding:6px 8px;text-align:left}}.note{{background:#fef3c7;padding:8px 12px;border-radius:6px;font-size:12px;margin:12px 0}}</style>
</head><body><h1>MaintenX AI — Fleet Maintenance Priority Report</h1>
<p><strong>Generated UTC:</strong> {ts} | <strong>Active Model:</strong> {ver} | <strong>Source:</strong> NASA C-MAPSS FD001 (Historical Simulation)</p>
<div class="note">Decision-support report only — NOT a certified industrial control output. Print or Save as PDF from your browser.</div>
<table><thead><tr><th>Asset ID</th><th>Status</th><th>Cycle</th><th>Est. RUL (cycles)</th><th>Conformal Interval</th><th>Risk Score</th></tr></thead>
<tbody>{trs}</tbody></table></body></html>"""
    return HTMLResponse(content=doc)


# Same-origin static frontend serving for lightweight single-service deployment
if settings.frontend_dist_dir.exists() and (settings.frontend_dist_dir / "index.html").exists():
    assets_dir = settings.frontend_dist_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="static-assets")

    @app.get("/", include_in_schema=False)
    def serve_spa_root():
        return FileResponse(settings.frontend_dist_dir / "index.html")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa_fallback(full_path: str):
        if full_path.startswith(("api/", "health", "ready", "metrics", "docs", "openapi.json")):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (settings.frontend_dist_dir / full_path).resolve()
        if str(candidate).startswith(str(settings.frontend_dist_dir.resolve())) and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(settings.frontend_dist_dir / "index.html")
