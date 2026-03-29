import json
import pytest
from fastapi.testclient import TestClient
from ml_service.app import create_app, MODEL
from types import SimpleNamespace


app = create_app()
client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert "status" in resp.json()

def test_predict_model_not_loaded():
    MODEL.model = None

    resp = client.post("/predict", json={"age": 30})
    assert resp.status_code == 503

def test_predict_real_model():
    real_run_id = "edfad2bc1f1e4681a4174ee5bb09bd35"
    MODEL.set(run_id=real_run_id)

    client = TestClient(app)
    resp = client.get("/health")
    print(resp.json())

    payload = {
        "age": 30,
        "workclass": "Private",
        "fnlwgt": 77053,
        "education": "Some-college",
        "education.num": 13,
        "marital.status": "Never-married",
        "occupation": "Sales",
        "relationship": "Not-in-family",
        "race": "White",
        "sex": "Male",
        "capital.gain": 0,
        "capital.loss": 0,
        "hours.per.week": 40,
        "native.country": "United-States"
    }

    resp = client.post(
        "/predict",
        content=json.dumps(payload),
        headers={"Content-Type": "application/json"}
    )

    assert resp.status_code == 200
    data = resp.json()
    assert "prediction" in data
    assert "probability" in data
    print("Real model prediction:", data)


def test_predict_missing_feature():
    payload = {"age": 30}
    resp = client.post("/predict", json=payload)

    assert resp.status_code in (400, 503)


def test_predict_invalid_types():
    payload = {"age": "not_a_number"}
    resp = client.post("/predict", json=payload)

    assert resp.status_code == 422


def test_update_model_success(monkeypatch):
    def fake_set(run_id):
        MODEL.run_id = run_id

    monkeypatch.setattr(MODEL, "set", fake_set)

    resp = client.post("/updateModel", json={"run_id": "new_run"})
    assert resp.status_code == 200
    assert resp.json()["run_id"] == "new_run"


def test_update_model_invalid(monkeypatch):
    def fail_set(run_id):
        raise ValueError("bad")

    monkeypatch.setattr(MODEL, "set", fail_set)

    resp = client.post("/updateModel", json={"run_id": "bad"})
    assert resp.status_code == 400


def test_update_model_failure(monkeypatch):
    def fail_set(run_id):
        raise RuntimeError("mlflow down")

    monkeypatch.setattr(MODEL, "set", fail_set)

    resp = client.post("/updateModel", json={"run_id": "bad"})
    assert resp.status_code == 500
