from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ml_service.app import create_app
from ml_service.model import ModelData


@pytest.fixture
def mock_estimator() -> MagicMock:
    m = MagicMock()
    m.feature_names_in_ = np.array(['age', 'education.num', 'sex'], dtype=object)
    m.predict_proba.return_value = np.array([[0.2, 0.8]])
    return m


@pytest.fixture(autouse=True)
def reset_global_model():
    import ml_service.app as app_module
    import ml_service.drift as drift_module

    app_module.MODEL.data = ModelData(model=None, run_id=None)
    drift_module.current_data_requests.clear()
    yield
    app_module.MODEL.data = ModelData(model=None, run_id=None)
    drift_module.current_data_requests.clear()


@pytest.fixture
def client(mock_estimator: MagicMock, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv('MLFLOW_TRACKING_URI', 'http://mlflow.test')
    monkeypatch.setenv('DEFAULT_RUN_ID', 'default-run-id')

    with (
        patch('ml_service.app.configure_mlflow'),
        patch('ml_service.app.start_drift_cron'),
        patch('ml_service.model.load_model', return_value=mock_estimator),
    ):
        app = create_app()
        with TestClient(app) as test_client:
            yield test_client


def test_predict_preprocess_keeps_only_model_features(client: TestClient, mock_estimator: MagicMock) -> None:
    captured: list = []

    def _capture_proba(X):
        captured.append(X)
        return np.array([[0.1, 0.9]])

    mock_estimator.predict_proba.side_effect = _capture_proba

    body = {
        'age': 39,
        'education_num': 13,
        'sex': 'Male',
        'unused_tracking_id': 'drop-me',
        'debug': {'nested': 'noise'},
    }
    response = client.post('/predict', json=body)
    assert response.status_code == 200

    assert len(captured) == 1
    df = captured[0]
    assert list(df.columns) == ['age', 'education.num', 'sex']
    assert df.shape == (1, 3)
    assert float(df.iloc[0]['age']) == 39.0
    assert df.iloc[0]['sex'] == 'Male'


def test_predict_success_response_shape(client: TestClient, mock_estimator: MagicMock) -> None:
    mock_estimator.predict_proba.return_value = np.array([[0.05, 0.95]])

    r = client.post(
        '/predict',
        json={
            'age': 25,
            'education.num': 10,
            'sex': 'Female',
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert set(data.keys()) == {'prediction', 'probability'}
    assert data['prediction'] in (0, 1)
    assert isinstance(data['probability'], (int, float))
    assert 0.0 <= float(data['probability']) <= 1.0
    assert data['prediction'] == 1
    assert data['probability'] == pytest.approx(0.95)


def test_update_model_invalid_run_id_returns_client_error(client: TestClient) -> None:
    with patch(
        'ml_service.model.load_model',
        side_effect=RuntimeError('Run not found: resource does not exist (404)'),
    ):
        r = client.post('/updateModel', json={'run_id': 'non-existent-run'})
    assert r.status_code in (400, 404)


def test_predict_missing_features_returns_400(client: TestClient) -> None:
    r = client.post('/predict', json={'age': 40})
    assert r.status_code == 400
    assert 'missing' in r.json()['detail'].lower()


def test_e2e_startup_default_model_and_predict(client: TestClient, mock_estimator: MagicMock) -> None:
    h = client.get('/health')
    assert h.status_code == 200
    assert h.json() == {'status': 'ok', 'run_id': 'default-run-id'}

    mock_estimator.predict_proba.return_value = np.array([[0.6, 0.4]])
    r = client.post(
        '/predict',
        json={
            'features': {
                'age': 31,
                'education.num': 9,
                'sex': 'Male',
            },
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body['prediction'] == 0
    assert body['probability'] == pytest.approx(0.4)
