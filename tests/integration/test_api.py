"""Integration tests for MaintenX AI FastAPI backend."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _sample_obs(unit_nr: int = 1, cycle: int = 10) -> dict:
    obs = {
        "unit_nr": unit_nr,
        "cycle": cycle,
        "op_setting_1": -0.0007,
        "op_setting_2": -0.0004,
        "op_setting_3": 100.0,
    }
    base = {
        1: 518.67, 2: 641.82, 3: 1589.70, 4: 1400.60, 5: 14.62,
        6: 21.61, 7: 554.36, 8: 2388.06, 9: 9046.19, 10: 1.30,
        11: 47.47, 12: 521.66, 13: 2388.02, 14: 8138.62, 15: 8.4195,
        16: 0.03, 17: 392.0, 18: 2388.0, 19: 100.0, 20: 39.06, 21: 23.4190,
    }
    for i, v in base.items():
        obs[f"sensor_{i}"] = v
    return obs


def test_health_and_metrics(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    m = client.get("/metrics")
    assert m.status_code == 200
    assert "maintenx_http_requests_total" in m.text


def test_ready_and_models_active(client):
    if not Path("models/registry/registry_index.json").exists():
        r = client.get("/ready")
        assert r.status_code == 503
        return
    r = client.get("/ready")
    assert r.status_code == 200
    assert "model_version" in r.json()

    ma = client.get("/api/v1/models/active")
    assert ma.status_code == 200
    assert "metadata" in ma.json()


def test_predict_rul_valid_and_invalid(client):
    bad = _sample_obs()
    bad["sensor_2"] = "not-a-number"
    r_bad = client.post("/api/v1/predict/rul", json={"observation": bad})
    assert r_bad.status_code == 422

    if not Path("models/registry/registry_index.json").exists():
        r_unavail = client.post("/api/v1/predict/rul", json={"observation": _sample_obs()})
        assert r_unavail.status_code == 503
        return

    r = client.post(
        "/api/v1/predict/rul",
        json={"observation": _sample_obs(1, 10), "history": [_sample_obs(1, 9)]},
    )
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["predicted_rul_cycles"] <= 125.0
    assert body["conformal_lower_cycles"] <= body["predicted_rul_cycles"] <= body["conformal_upper_cycles"]
    assert "model_version" in body
    assert "prediction_timestamp_utc" in body


def test_batch_predict_and_maintenance_workflow(client):
    if not Path("models/registry/registry_index.json").exists():
        pytest.skip("Trained model artifact not present yet.")
    rb = client.post(
        "/api/v1/predict/batch",
        json={"observations": [_sample_obs(1, 1), _sample_obs(1, 2), _sample_obs(2, 1)], "return_last_per_unit": True},
    )
    assert rb.status_code == 200
    assert rb.json()["count"] == 2

    cm = client.post(
        "/api/v1/maintenance",
        json={
            "asset_id": "FD001-E001",
            "action_type": "inspection",
            "priority": "high",
            "summary": "Scheduled test borescope review triggered by automated test suite.",
            "technician": "QA Engineer",
        },
    )
    assert cm.status_code == 200
    lm = client.get("/api/v1/maintenance")
    assert lm.status_code == 200
    assert lm.json()["count"] >= 1


def test_assets_replay_and_monitoring(client):
    ra = client.get("/api/v1/assets")
    assert ra.status_code == 200
    assert "assets" in ra.json()

    rm = client.get("/api/v1/monitoring")
    assert rm.status_code == 200
    assert "distinction_note" in rm.json()

    if Path("data/raw/test_FD001.txt").exists():
        rr = client.get("/api/v1/replay/engines/1?subset=FD001&score_with_model=false")
        assert rr.status_code == 200
        assert "No Future RUL Target Exposed" in rr.json()["data_label"]
        assert rr.json()["n_cycles"] > 0
