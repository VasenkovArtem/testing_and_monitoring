"""
E2E тесты для полного сервиса.

Требуют запущенный MLflow и реальную модель.
Запускать вручную при наличии инфраструктуры.
"""
import os
import pytest
from fastapi.testclient import TestClient

from ml_service.app import create_app


@pytest.mark.skipif(
    not os.getenv('MLFLOW_TRACKING_URI') or not os.getenv('DEFAULT_RUN_ID'),
    reason='Требуется MLFLOW_TRACKING_URI и DEFAULT_RUN_ID'
)
class TestE2E:
    @pytest.fixture(scope='class')
    def client(self):
        app = create_app()
        return TestClient(app)

    def test_full_flow(self, client):
        health_resp = client.get('/health')
        assert health_resp.status_code == 200
        assert health_resp.json()['status'] == 'ok'
        
        predict_payload = {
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
            'native.country': 'United-States'
        }
        
        predict_resp = client.post('/predict', json=predict_payload)
        assert predict_resp.status_code == 200
        data = predict_resp.json()
        assert 'prediction' in data
        assert 'probability' in data
