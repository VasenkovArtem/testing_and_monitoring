import pytest
from fastapi.testclient import TestClient
from mlflow.exceptions import MlflowException

from ml_service.app import create_app


def test_health_ok(mock_load_model):
    with TestClient(create_app()) as client:
        r = client.get('/health')
        assert r.status_code == 200
        body = r.json()
        assert body['status'] == 'ok'
        assert body['run_id']


def test_metrics_exposes_prometheus(mock_load_model):
    with TestClient(create_app()) as client:
        r = client.get('/metrics')
        assert r.status_code == 200
        text = r.text
        assert 'ml_http_requests_total' in text or 'python_info' in text


def test_predict_success(mock_load_model):
    with TestClient(create_app()) as client:
        payload = {
            'age': 39,
            'workclass': 'State-gov',
            'fnlwgt': 77516,
            'education': 'Bachelors',
            'education.num': 13,
            'marital.status': 'Never-married',
            'occupation': 'Adm-clerical',
            'relationship': 'Not-in-family',
            'race': 'White',
            'sex': 'Male',
            'capital.gain': 2174,
            'capital.loss': 0,
            'hours.per.week': 40,
            'native.country': 'United-States',
        }
        r = client.post('/predict', json=payload)
        assert r.status_code == 200
        data = r.json()
        assert 'prediction' in data and 'probability' in data
        assert data['probability'] == pytest.approx(0.85)


def test_predict_missing_features(mock_load_model):
    with TestClient(create_app()) as client:
        r = client.post('/predict', json={'age': 30})
        assert r.status_code == 422


def test_update_model_invalid_run_id(mock_load_model):
    with TestClient(create_app()) as client:
        r = client.post('/updateModel', json={'run_id': '!!!bad!!!'})
        assert r.status_code == 422


def test_update_model_mlflow_not_found(mock_load_model, monkeypatch: pytest.MonkeyPatch):
    with TestClient(create_app()) as client:

        def boom(**kwargs):
            raise MlflowException('RESOURCE_DOES_NOT_EXIST: run not found')

        monkeypatch.setattr('ml_service.mlflow_utils.load_model', boom)
        r = client.post(
            '/updateModel',
            json={'run_id': '01234567-89ab-cdef-0123-456789abcdef'},
        )
        assert r.status_code == 404
