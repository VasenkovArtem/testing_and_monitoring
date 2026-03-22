import pytest
from unittest.mock import Mock, patch

from ml_service.model import Model


class TestModel:
    @patch('ml_service.model.load_model')
    def test_model_set_and_get(self, mock_load_model):
        mock_pipeline = Mock()
        mock_pipeline.feature_names_in_ = ['age', 'education']
        mock_load_model.return_value = mock_pipeline
        
        model = Model()
        model.set(run_id='test_run')
        
        data = model.get()
        assert data.model == mock_pipeline
        assert data.run_id == 'test_run'
        mock_load_model.assert_called_once_with(run_id='test_run')

    @patch('ml_service.model.load_model')
    def test_model_features_property(self, mock_load_model):
        mock_pipeline = Mock()
        mock_pipeline.feature_names_in_ = ['age', 'education', 'hours.per.week']
        mock_load_model.return_value = mock_pipeline
        
        model = Model()
        model.set(run_id='test_run')
        
        assert model.features == ['age', 'education', 'hours.per.week']

    def test_model_initial_state(self):
        model = Model()
        data = model.get()
        
        assert data.model is None
        assert data.run_id is None
