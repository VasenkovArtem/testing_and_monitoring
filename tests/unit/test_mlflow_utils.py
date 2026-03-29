import pytest
from unittest.mock import Mock, patch
from sklearn.pipeline import Pipeline
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import ErrorCode, RESOURCE_DOES_NOT_EXIST

from ml_service.exceptions import WrongRunId, ModelNotFound
from ml_service.mlflow_utils import get_model_uri, load_model


_RUN_NOT_FOUND = ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


class TestGetModelUri:
    @patch('ml_service.mlflow_utils.mlflow.get_run')
    @patch('ml_service.mlflow_utils.MlflowClient')
    def test_get_model_uri_success(self, mock_client_cls, mock_get_run):
        mock_get_run.return_value = Mock()
        mock_artifact = Mock()
        mock_artifact.path = 'model'
        mock_client_cls.return_value.list_artifacts.return_value = [mock_artifact]

        uri = get_model_uri('valid_run_id')
        
        assert uri == 'runs:/valid_run_id/model'
        mock_get_run.assert_called_once_with('valid_run_id')
        mock_client_cls.return_value.list_artifacts.assert_called_once_with('valid_run_id')

    @patch('ml_service.mlflow_utils.mlflow.get_run')
    def test_get_model_uri_run_not_found(self, mock_get_run):
        exc = MlflowException('Run not found', error_code=RESOURCE_DOES_NOT_EXIST)
        exc.error_code = _RUN_NOT_FOUND
        mock_get_run.side_effect = exc

        with pytest.raises(WrongRunId):
            get_model_uri('invalid_run_id')

    @patch('ml_service.mlflow_utils.mlflow.get_run')
    @patch('ml_service.mlflow_utils.MlflowClient')
    def test_get_model_uri_model_not_found(self, mock_client_cls, mock_get_run):
        mock_get_run.return_value = Mock()
        mock_artifact = Mock()
        mock_artifact.path = 'metrics'
        mock_client_cls.return_value.list_artifacts.return_value = [mock_artifact]

        with pytest.raises(ModelNotFound):
            get_model_uri('run_without_model')


class TestLoadModel:
    @patch('ml_service.mlflow_utils.mlflow.sklearn.load_model')
    @patch('ml_service.mlflow_utils.get_model_uri')
    def test_load_model_with_run_id(self, mock_get_uri, mock_load):
        mock_get_uri.return_value = 'runs:/test_run/model'
        mock_model = Mock(spec=Pipeline)
        mock_load.return_value = mock_model

        result = load_model(run_id='test_run')

        assert result == mock_model
        mock_get_uri.assert_called_once_with('test_run')
        mock_load.assert_called_once_with('runs:/test_run/model')

    @patch('ml_service.mlflow_utils.mlflow.sklearn.load_model')
    def test_load_model_with_model_uri(self, mock_load):
        mock_model = Mock(spec=Pipeline)
        mock_load.return_value = mock_model

        result = load_model(model_uri='models:/MyModel/Production')

        assert result == mock_model
        mock_load.assert_called_once_with('models:/MyModel/Production')
