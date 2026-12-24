import pytest
from fastapi.testclient import TestClient

from src.api.app import app
from src.api.services import model_service

client = TestClient(app)

SAMPLE_CLIENT = {
    "LIMIT_BAL": 20000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "AGE": 24,
    "PAY_0": 2,
    "PAY_2": 2,
    "PAY_3": -1,
    "PAY_4": -1,
    "PAY_5": -2,
    "PAY_6": -2,
    "BILL_AMT1": 3913,
    "BILL_AMT2": 3102,
    "BILL_AMT3": 689,
    "BILL_AMT4": 0,
    "BILL_AMT5": 0,
    "BILL_AMT6": 0,
    "PAY_AMT1": 0,
    "PAY_AMT2": 689,
    "PAY_AMT3": 0,
    "PAY_AMT4": 0,
    "PAY_AMT5": 0,
    "PAY_AMT6": 0,
}


def test_root_and_health():
    resp_root = client.get("/")
    assert resp_root.status_code == 200
    assert "alive" in resp_root.json()["message"].lower()

    resp_health = client.get("/health")
    assert resp_health.status_code == 200
    assert "status" in resp_health.json()


def test_metrics_and_ab_stats_endpoints():
    resp_metrics = client.get("/metrics")
    assert resp_metrics.status_code == 200
    assert "credit_scoring_models_loaded" in resp_metrics.text

    resp_ab = client.get("/ab-stats")
    assert resp_ab.status_code == 200
    assert "versions" in resp_ab.json()


@pytest.mark.skipif(not model_service.is_ready, reason="ONNX artifacts not present in environment")
def test_predict_ab_versions_and_metrics():
    for version in ("v1_fp32", "v2_int8"):
        resp = client.post(f"/predict?model_version={version}", json=SAMPLE_CLIENT)
        assert resp.status_code == 200
        body = resp.json()
        assert body["model_version"] == version
        assert body["default_prediction"] in (0, 1)
        assert 0.0 <= body["default_probability"] <= 1.0
        assert body["latency_ms"] >= 0.0

    resp_auto = client.post("/predict", json=SAMPLE_CLIENT)
    assert resp_auto.status_code == 200
    assert resp_auto.json()["model_version"] in ("v1_fp32", "v2_int8")
    assert "credit_scoring_requests_total" in client.get("/metrics").text
    stats = client.get("/ab-stats").json()["versions"]
    assert stats["v1_fp32"]["requests"] >= 1
    assert stats["v2_int8"]["requests"] >= 1
