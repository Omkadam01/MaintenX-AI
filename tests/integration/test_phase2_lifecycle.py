"""Phase 2 expanded tests: auth boundaries, promotion/rollback, alert ack, 3-way split."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.main import app
from src.data.loader import load_subset
from src.models.train_phase2 import create_3way_engine_split


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_auth_boundary_on_mutating_endpoints(client, monkeypatch):
    monkeypatch.setattr(settings, "api_key", "secret-test-key-123")
    payload = {
        "asset_id": "FD001-E002",
        "action_type": "inspection",
        "priority": "medium",
        "summary": "Auth boundary verification check.",
        "technician": "Security QA",
    }
    r_no_key = client.post("/api/v1/maintenance", json=payload)
    assert r_no_key.status_code == 401

    r_bad_key = client.post("/api/v1/maintenance", json=payload, headers={"X-API-Key": "wrong"})
    assert r_bad_key.status_code == 401

    r_ok = client.post("/api/v1/maintenance", json=payload, headers={"X-API-Key": "secret-test-key-123"})
    assert r_ok.status_code == 200


def test_model_promotion_and_rollback_audit(client):
    reg_path = Path("models/registry/registry_index.json")
    if not reg_path.exists():
        pytest.skip("Registry index not present.")
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    active = reg["active_version"]

    r = client.post(
        "/api/v1/models/promote",
        json={"version": active, "approved_by": "QA Auditor", "reason": "Phase 2 lifecycle reload verification"},
    )
    assert r.status_code == 200
    assert r.json()["reloaded"] is True

    r_miss = client.post(
        "/api/v1/models/promote",
        json={"version": "nonexistent-v9.9.9", "approved_by": "QA Auditor", "reason": "Negative test"},
    )
    assert r_miss.status_code == 404

    audit = client.get("/api/v1/audit")
    assert audit.status_code == 200
    assert any(e["event_type"] == "model_promoted" for e in audit.json()["events"])


def test_alert_acknowledge_workflow(client):
    alerts = client.get("/api/v1/alerts").json().get("alerts", [])
    if not alerts:
        pytest.skip("No alerts seeded in DB.")
    target_id = alerts[0]["id"]
    r = client.post(
        f"/api/v1/alerts/{target_id}/acknowledge",
        json={"acknowledged_by": "Reliability Engineer", "note": "Verified in Phase 2 test"},
    )
    assert r.status_code == 200
    assert r.json()["status"] == "acknowledged"


def test_security_headers_present(client):
    r = client.get("/health")
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    assert r.headers.get("X-Frame-Options") == "DENY"
    assert r.headers.get("Referrer-Policy") == "no-referrer"


def test_payload_rejects_missing_sensor_field(client):
    r = client.post("/api/v1/predict/rul", json={"observation": {"unit_nr": 1, "cycle": 1}})
    assert r.status_code == 422


def test_replay_endpoint_never_exposes_rul_target(client):
    if not Path("data/raw/test_FD001.txt").exists():
        pytest.skip("FD001 raw data not present.")
    r = client.get("/api/v1/replay/engines/1?subset=FD001&score_with_model=true")
    assert r.status_code == 200
    body = r.json()
    assert body["n_cycles"] == len(body["observations"]) == len(body["predictions"])
    assert "rul" not in body["observations"][0]
    assert "rul_true" not in body["observations"][0]


def test_3way_engine_split_strict_disjoint():
    if not Path("data/raw/train_FD001.txt").exists():
        pytest.skip("FD001 raw data not present.")
    tr_full, _, _ = load_subset(Path("data/raw"), "FD001", rul_cap=125)
    tr, va, ca = create_3way_engine_split(tr_full, val_frac=0.15, cal_frac=0.15, seed=42)
    assert len(set(tr) & set(va)) == 0
    assert len(set(tr) & set(ca)) == 0
    assert len(set(va) & set(ca)) == 0
    assert len(tr) + len(va) + len(ca) == 100
