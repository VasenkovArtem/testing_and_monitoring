import pytest
from unittest.mock import Mock, patch
from ml_service.model import Model, ModelData, ModelLoadingError

import warnings
warnings.filterwarnings("ignore")


class TestModel:
    """Tests for Model container class."""

    def test_model_get_initial_state(self):
        """Test initial model state is empty."""
        model = Model()
        data = model.get()
        
        assert data.model is None
        assert data.run_id is None

    def test_model_set_success(self):
        """Test successful model update."""
        mock_pipeline = Mock()
        mock_pipeline.feature_names_in_ = ['age', 'workclass']
        
        with patch('ml_service.model.load_model', return_value=mock_pipeline):
            model = Model()
            model.set(run_id="test_run_123")
            
            data = model.get()
            assert data.run_id == "test_run_123"
            assert data.model is not None

    def test_model_set_failure(self):
        """Test model update with invalid run_id."""
        with patch('ml_service.model.load_model', side_effect=ModelLoadingError("Invalid run_id")):
            model = Model()
            
            with pytest.raises(ModelLoadingError):
                model.set(run_id="invalid_run_id")

    def test_model_features_property(self):
        """Test features property returns correct list."""
        mock_pipeline = Mock()
        mock_pipeline.feature_names_in_ = ['age', 'workclass', 'fnlwgt']
        
        model = Model()
        model.data = ModelData(model=mock_pipeline, run_id="test_run")
        
        features = model.features
        assert features == ['age', 'workclass', 'fnlwgt']

    def test_model_features_empty_when_no_model(self):
        """Test features property returns empty list when no model."""
        model = Model()
        features = model.features
        
        assert features == []

    def test_model_thread_safety(self):
        """Test that model operations are thread-safe."""
        import threading
        
        mock_pipeline = Mock()
        mock_pipeline.feature_names_in_ = ['age']
        
        model = Model()
        errors = []
        
        def set_model():
            try:
                with patch('ml_service.model.load_model', return_value=mock_pipeline):
                    model.set(run_id="test_run")
            except Exception as e:
                errors.append(e)
        
        threads = [threading.Thread(target=set_model) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert len(errors) == 0
        assert model.get().run_id == "test_run"