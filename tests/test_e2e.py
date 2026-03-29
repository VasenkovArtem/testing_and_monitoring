import pytest
import os
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch

from ml_service.app import create_app

import warnings
warnings.filterwarnings("ignore")


class TestE2E:
    """End-to-end tests for the entire service."""

    def test_service_startup_and_health(self):
        """Test that service starts and health endpoint works."""
        app = create_app()
        client = TestClient(app)
        
        response = client.get('/health')
        assert response.status_code == 200
        assert 'status' in response.json()

    def test_full_prediction_flow(self):
        """Test complete prediction flow from request to response."""
        app = create_app()
        client = TestClient(app)
        
        mock_pipeline = Mock()
        mock_pipeline.feature_names_in_ = [
            'age', 'workclass', 'fnlwgt', 'education', 'education.num',
            'marital.status', 'occupation', 'relationship', 'race', 'sex',
            'capital.gain', 'capital.loss', 'hours.per.week', 'native.country'
        ]
        mock_pipeline.predict_proba.return_value = [[0.3, 0.7]]
        
        mock_model_data = Mock()
        mock_model_data.model = mock_pipeline
        mock_model_data.run_id = "test_run_e2e"
        
        with patch('ml_service.app.MODEL') as mock_model:
            mock_model.get.return_value = mock_model_data
            mock_model.features = mock_pipeline.feature_names_in_
            
            request_data = {
                'age': 39, 'workclass': 'State-gov', 'fnlwgt': 77516,
                'education': 'Bachelors', 'education_num': 13,
                'marital_status': 'Never-married', 'occupation': 'Adm-clerical',
                'relationship': 'Not-in-family', 'race': 'White', 'sex': 'Male',
                'capital_gain': 2174, 'capital_loss': 0,
                'hours_per_week': 40, 'native_country': 'United-States'
            }
            
            predict_response = client.post('/predict', json=request_data)
            assert predict_response.status_code == 200
            
            result = predict_response.json()
            assert 'prediction' in result
            assert 'probability' in result
            assert result['prediction'] == 1  # 0.7 >= 0.5
            assert result['probability'] == 0.7

    def test_model_update_and_predict_flow(self):
        """Test model update followed by prediction."""
        app = create_app()
        client = TestClient(app)
        
        mock_pipeline = Mock()
        mock_pipeline.feature_names_in_ = ['age', 'workclass']
        mock_pipeline.predict_proba.return_value = [[0.4, 0.6]]
        
        mock_model_data = Mock()
        mock_model_data.model = mock_pipeline
        mock_model_data.run_id = "updated_run_e2e"
        
        with patch('ml_service.app.MODEL') as mock_model:
            mock_model.get.return_value = mock_model_data
            mock_model.features = mock_pipeline.feature_names_in_
            
            # Update model
            update_response = client.post('/updateModel', json={'run_id': 'updated_run_e2e'})
            assert update_response.status_code == 200
            
            # Predict with new model
            request_data = {
                'age': 39, 'workclass': 'State-gov',
                'fnlwgt': 77516, 'education': 'Bachelors', 'education_num': 13,
                'marital_status': 'Never-married', 'occupation': 'Adm-clerical',
                'relationship': 'Not-in-family', 'race': 'White', 'sex': 'Male',
                'capital_gain': 2174, 'capital_loss': 0,
                'hours_per_week': 40, 'native_country': 'United-States'
            }
            
            predict_response = client.post('/predict', json=request_data)
            assert predict_response.status_code == 200

    def test_error_handling_end_to_end(self):
        """Test error handling throughout the service."""
        app = create_app()
        client = TestClient(app)
        
        # Test with empty model
        mock_model_data = Mock()
        mock_model_data.model = None
        mock_model_data.run_id = None
        
        with patch('ml_service.app.MODEL') as mock_model:
            mock_model.get.return_value = mock_model_data
            
            response = client.post('/predict', json={'age': 39})
            assert response.status_code == 503

    def test_concurrent_requests(self):
        """Test service handles concurrent requests."""
        import threading
        
        app = create_app()
        client = TestClient(app)
        
        mock_pipeline = Mock()
        mock_pipeline.feature_names_in_ = ['age']
        mock_pipeline.predict_proba.return_value = [[0.5, 0.5]]
        
        mock_model_data = Mock()
        mock_model_data.model = mock_pipeline
        mock_model_data.run_id = "concurrent_test"
        
        errors = []
        
        def make_request():
            try:
                with patch('ml_service.app.MODEL') as mock_model:
                    mock_model.get.return_value = mock_model_data
                    mock_model.features = ['age']
                    
                    response = client.post('/predict', json={'age': 39})
                    if response.status_code != 200:
                        errors.append(response.status_code)
            except Exception as e:
                errors.append(str(e))
        
        threads = [threading.Thread(target=make_request) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert len(errors) == 0