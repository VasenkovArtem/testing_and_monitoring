import numpy as np
import pytest
from fastapi.testclient import TestClient
from ml_service.app import app, MODEL


client = TestClient(app)

class DummyModel:
    feature_names_in_ = [
        "age", "workclass", "fnlwgt", "education", "education.num",
        "marital.status", "occupation", "relationship", "race", "sex",
        "capital.gain", "capital.loss", "hours.per.week", "native.country"
    ]

    def predict_proba(self, X):
        import numpy as np
        return np.array([[0.2, 0.8]])


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()


def test_predict_invalid_input():
    response = client.post("/predict", json={"age": -10})
    assert response.status_code == 422


def test_update_model_invalid_run_id():
    response = client.post("/updateModel", json={"run_id": "wrong_id"})
    assert response.status_code == 400


def test_predict_partial_missing(monkeypatch):
    MODEL.data = MODEL.data._replace(model=DummyModel(), run_id="test")
    payload = {"age": 30}  # остальное пропущено
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "Missing required features" in response.json()["detail"]


def test_predict_success(monkeypatch):
    MODEL.data = MODEL.data._replace(model=DummyModel(), run_id="test")
    payload = {
        "age": 30,
        "workclass": "Private",
        "fnlwgt": 100000,
        "education": "Bachelors",
        "education.num": 13,
        "marital.status": "Single",
        "occupation": "Tech",
        "relationship": "Not-in-family",
        "race": "White",
        "sex": "Male",
        "capital.gain": 0,
        "capital.loss": 0,
        "hours.per.week": 40,
        "native.country": "United-States"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    json_data = response.json()
    assert "prediction" in json_data
    assert "probability" in json_data
    assert 0 <= json_data["probability"] <= 1