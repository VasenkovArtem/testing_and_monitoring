from unittest.mock import Mock, patch
import pytest
from fastapi.testclient import TestClient

from ml_service.app import create_app


@pytest.fixture
def mock_model():
    model = Mock()
    model.predict_proba.return_value = [[0.3, 0.7]]
    model.feature_names_in_ = ['age', 'education', 'hours.per.week']
    return model


@pytest.fixture
def app_with_mock_model(mock_model):
    with patch('ml_service.app.configure_mlflow'), \
         patch('ml_service.app.config.default_run_id', return_value='test_run'), \
         patch('ml_service.mlflow_utils.load_model', return_value=mock_model):
        app = create_app()
        yield app


@pytest.fixture
def client(app_with_mock_model):
    return TestClient(app_with_mock_model)


class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        response = client.get('/health')
        
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'ok'
        assert 'run_id' in data


class TestPredictEndpoint:
    def test_predict_success(self, client):
        payload = {
            'age': 30,
            'education': 'Bachelors',
            'hours.per.week': 40
        }
        
        response = client.post('/predict', json=payload)
        
        assert response.status_code == 200
        data = response.json()
        assert 'prediction' in data
        assert 'probability' in data
        assert data['prediction'] in [0, 1]
        assert 0 <= data['probability'] <= 1

    def test_predict_missing_features(self, client):
        payload = {
            'age': 30
        }
        
        response = client.post('/predict', json=payload)
        
        assert response.status_code == 422
        data = response.json()
        assert data['detail'] == 'Missing required features for model inference.'
        assert set(data['missing_features']) == {'education', 'hours.per.week'}

    def test_predict_invalid_type(self, client):
        payload = {
            'age': 'not_a_number',
            'education': 'Bachelors'
        }
        
        response = client.post('/predict', json=payload)
        
        assert response.status_code == 422


class TestUpdateModelEndpoint:
    @patch('ml_service.app.MODEL.set')
    def test_update_model_success(self, mock_set, client):
        payload = {'run_id': 'new_run_id'}
        
        response = client.post('/updateModel', json=payload)
        
        assert response.status_code == 200
        data = response.json()
        assert data['run_id'] == 'new_run_id'
        mock_set.assert_called_once_with(run_id='new_run_id')

    @patch('ml_service.mlflow_utils.mlflow.get_run')
    def test_update_model_wrong_run_id(self, mock_get_run, client):
        from mlflow.exceptions import MlflowException
        from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, ErrorCode
        
        exc = MlflowException('Run not found', error_code=RESOURCE_DOES_NOT_EXIST)
        exc.error_code = ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)
        mock_get_run.side_effect = exc
        
        payload = {'run_id': 'invalid_run'}
        response = client.post('/updateModel', json=payload)
        
        assert response.status_code == 404
        assert 'Run ID not found' in response.json()['detail']

    @patch('ml_service.mlflow_utils.mlflow.get_run')
    @patch('ml_service.mlflow_utils.MlflowClient')
    def test_update_model_no_artifact(self, mock_client_cls, mock_get_run, client):
        mock_get_run.return_value = Mock()
        mock_artifact = Mock()
        mock_artifact.path = 'metrics'
        mock_client_cls.return_value.list_artifacts.return_value = [mock_artifact]
        
        payload = {'run_id': 'run_without_model'}
        response = client.post('/updateModel', json=payload)
        
        assert response.status_code == 404
        assert 'Model artifact not found' in response.json()['detail']
