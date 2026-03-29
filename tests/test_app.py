from mlflow.exceptions import MlflowException
import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient
from mlflow.exceptions import MlflowException

from ml_service.app import create_app
from ml_service.model import Model, ModelData

import warnings
warnings.filterwarnings("ignore")


class TestAppEndpoints:
    """Tests for FastAPI endpoint handlers."""

    def test_health_endpoint_ok(self, client, mock_model_container):
        """Test health endpoint returns ok status."""
        with patch('ml_service.app.MODEL', mock_model_container):
            response = client.get('/health')
            
            assert response.status_code == 200
            data = response.json()
            assert data['status'] == 'ok'
            assert 'run_id' in data

    def test_health_endpoint_degraded(self, client):
        """Test health endpoint returns degraded when model not loaded."""
        mock_container = Model()
        with patch('ml_service.app.MODEL', mock_container):
            response = client.get('/health')
            
            assert response.status_code == 200
            data = response.json()
            assert data['status'] == 'degraded'

    def test_predict_success(self, client, mock_model_container, valid_predict_request):
        """Test successful prediction."""
        with patch('ml_service.app.MODEL', mock_model_container):
            response = client.post('/predict', json=valid_predict_request.dict())
            
            assert response.status_code == 200
            data = response.json()
            assert 'prediction' in data
            assert 'probability' in data
            assert data['prediction'] in [0, 1]
            assert 0 <= data['probability'] <= 1

    def test_predict_model_not_loaded(self, client):
        """Test prediction when model is not loaded."""
        mock_container = Model()
        with patch('ml_service.app.MODEL', mock_container):
            response = client.post('/predict', json={'age': 39})
            
            assert response.status_code == 503
            assert 'Model is not loaded' in response.json()['detail']

    def test_predict_missing_required_field(self, client, mock_model_container, partial_predict_request):
        """Test prediction with missing required field."""
        with patch('ml_service.app.MODEL', mock_model_container):
            response = client.post('/predict', json=partial_predict_request.dict())
            
            assert response.status_code == 400
            assert 'Missing required feature' in response.json()['detail']

    def test_predict_invalid_input_type(self, client, mock_model_container):
        """Test prediction with invalid input type."""
        invalid_request = {
            'age': 'not_a_number',  # должно быть int
            'workclass': 'State-gov',
            'fnlwgt': 77516,
            'education': 'Bachelors',
            'education_num': 13,
            'marital_status': 'Never-married',
            'occupation': 'Adm-clerical',
            'relationship': 'Not-in-family',
            'race': 'White',
            'sex': 'Male',
            'capital_gain': 2174,
            'capital_loss': 0,
            'hours_per_week': 40,
            'native_country': 'United-States'
        }
        
        with patch('ml_service.app.MODEL', mock_model_container):
            response = client.post('/predict', json=invalid_request)
            
            assert response.status_code == 400

    def test_update_model_success(self, client, mock_model_container):
        """Test successful model update."""
        # mock load_model, чтобы не было реального запроса к MLflow
        with patch('ml_service.app.MODEL', mock_model_container):
            with patch('ml_service.model.load_model', return_value=mock_model_container.get().model):
                response = client.post('/updateModel', json={'run_id': 'new_run_id_456'})
                
                assert response.status_code == 200
                data = response.json()
                assert data['run_id'] == 'new_run_id_456'

    def test_update_model_invalid_run_id(self, client):
        """Test model update with invalid run_id."""
        mock_container = Model()
        
        def mock_set(run_id):
            from ml_service.model import ModelLoadingError
            raise ModelLoadingError(f"Invalid run_id: {run_id}")
        
        mock_container.set = mock_set
        
        with patch('ml_service.app.MODEL', mock_container):
            response = client.post('/updateModel', json={'run_id': 'invalid_run_id'})
            
            assert response.status_code == 400
            assert 'Invalid run_id' in response.json()['detail']

    def test_update_model_not_found(self, client):
        """Test model update with non-existent run_id."""
        with patch('ml_service.model.load_model') as mock_load:
            from mlflow.exceptions import MlflowException

            mock_load.side_effect = MlflowException(
                "RESOURCE_DOES_NOT_EXIST: Run with id=non_existent_run not found"
            )
            
            response = client.post('/updateModel', json={'run_id': 'non_existent_run'})
            
            assert response.status_code == 404
            data = response.json()
            assert "not found" in data['detail'].lower() or "404" in str(response.status_code)

    def test_predict_model_prediction_error(self, client, mock_model_container):
        """Test prediction when model throws error."""
        mock_model_container.data.model.predict_proba.side_effect = Exception("Prediction failed")
        
        with patch('ml_service.app.MODEL', mock_model_container):
            request = {
                'age': 39, 'workclass': 'State-gov', 'fnlwgt': 77516,
                'education': 'Bachelors', 'education_num': 13,
                'marital_status': 'Never-married', 'occupation': 'Adm-clerical',
                'relationship': 'Not-in-family', 'race': 'White', 'sex': 'Male',
                'capital_gain': 2174, 'capital_loss': 0,
                'hours_per_week': 40, 'native_country': 'United-States'
            }
            response = client.post('/predict', json=request)
            
            assert response.status_code == 400
            assert 'Prediction failed' in response.json()['detail']