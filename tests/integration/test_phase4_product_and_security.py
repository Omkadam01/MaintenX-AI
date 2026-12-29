"""Phase 4 tests: CSV ingestion, demo-mode lockdown, rate limit, exports, and SPA serving."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.main import _RATE_BUCKETS, app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_system_info_and_active_model_consistency(client):
    r = client.get("/api/v1/system/info")
    assert r.status_code == 200
    body = r.json()
    assert body["version"] == "2.1.0"
    assert body["active_model_version"] == "fd001-xgboost-v2.0.0"
    assert body["active_model_algorithm"] == "xgboost"


def test_csv_sample_and_compatible_validation_with_inference(client):
    if not Path("data/raw/test_FD001.txt").exists():
        pytest.skip("FD001 raw data not present.")
    s = client.get("/api/v1/ingest/sample-csv")
    assert s.status_code == 200
    assert "text/csv" in s.headers["content-type"]

    r = client.post("/api/v1/ingest/validate", json={"csv_text": s.text, "run_inference": True})
    assert r.status_code == 200
    body = r.json()
    assert body["compatible"] is True
    assert body["persisted"] is False
    assert body["row_count"] == 30
    assert len(body["predictions"]) == 1
    assert body["model_version"] == "fd001-xgboost-v2.0.0"


def test_csv_rejects_incompatible_arbitrary_machinery_schema(client):
    bad_csv = "timestamp,motor_rpm,vibration_mm_s,current_amp\n2026-01-01,1450,2.3,8.1\n"
    r = client.post("/api/v1/ingest/validate", json={"csv_text": bad_csv, "run_inference": True})
    assert r.status_code == 200
    body = r.json()
    assert body["compatible"] is False
    assert body["predictions"] == []
    assert any("Incompatible schema" in e for e in body["errors"])


def test_csv_rejects_duplicates_and_non_numeric(client):
    if not Path("data/raw/test_FD001.txt").exists():
        pytest.skip("FD001 raw data not present.")
    s = client.get("/api/v1/ingest/sample-csv").text.strip().splitlines()
    dup_csv = "\n".join([s[0], s[1], s[1]])
    r = client.post("/api/v1/ingest/validate", json={"csv_text": dup_csv, "run_inference": False})
    assert r.status_code == 200
    assert r.json()["compatible"] is False
    assert any("duplicate" in e.lower() for e in r.json()["errors"])


def test_public_demo_mode_blocks_all_persistent_mutations(client, monkeypatch):
    monkeypatch.setattr(settings, "demo_mode", True)

    r1 = client.post("/api/v1/models/promote", json={"version": "fd001-xgboost-v2.0.0", "approved_by": "anon", "reason": "demo attack"})
    assert r1.status_code == 403

    r2 = client.post("/api/v1/alerts/1/acknowledge", json={"acknowledged_by": "anon"})
    assert r2.status_code == 403

    r3 = client.post("/api/v1/maintenance", json={"asset_id": "FD001-E001", "action_type": "inspection", "priority": "low", "summary": "blocked in demo", "technician": "anon"})
    assert r3.status_code == 403


def test_rate_limiter_enforces_limit(client, monkeypatch):
    _RATE_BUCKETS.clear()
    monkeypatch.setattr(settings, "rate_limit_rpm", 3)
    assert client.get("/api/v1/system/info").status_code == 200
    assert client.get("/api/v1/system/info").status_code == 200
    assert client.get("/api/v1/system/info").status_code == 200
    assert client.get("/api/v1/system/info").status_code == 429
    _RATE_BUCKETS.clear()


def test_exportable_fleet_csv_and_html_reports(client):
    rc = client.get("/api/v1/reports/fleet.csv")
    assert rc.status_code == 200
    assert "asset_id,subset,health_status" in rc.text
    if Path("data/raw/test_FD001.txt").exists():
        assert "fd001-xgboost-v2.0.0" in rc.text

    rh = client.get("/api/v1/reports/fleet.html")
    assert rh.status_code == 200
    assert "MaintenX AI — Fleet Maintenance Priority Report" in rh.text
    assert "fd001-xgboost-v2.0.0" in rh.text
