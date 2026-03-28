import pytest
from fastapi.testclient import TestClient
from ml_service.app import app

client = TestClient(app)


def test_read_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()

def test_predict_success():
    payload = {
        "age": 1000,
        "workclass": "idk",
        "education": "OberShturmBanF***r",
        "marital_status": "no",
        "occupation": "hz",
        "relationship": "alone",
        "race": "pink",
        "sex": "none",
        "capital_gain": 10,
        "capital_loss": 0,
        "hours_per_week": 10,
        "native_country": "third ***ch",
    }
    response = client.post("/predict", json=payload)

    assert response.status_code in [200, 503]
    if response.status_code == 200:
        data = response.json()
        assert "prediction" in data
        assert "probability" in data
        assert 0 <= data["probability"] <= 1

def test_predict_invalid_data():
    payload = {"age": "hahaha"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_update_model_invalid_id():
    payload = {"run_id": "no_id"}
    response = client.post("/updateModel", json=payload)
    assert response.status_code == 404

def test_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "http_requests_total" in response.text
