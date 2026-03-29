import mlflow
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import ErrorCode, RESOURCE_DOES_NOT_EXIST
from mlflow.tracking import MlflowClient

from ml_service import config
from ml_service.exceptions import ModelNotFound, WrongRunId

_RUN_NOT_FOUND = ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


def configure_mlflow() -> None:
    uri = config.tracking_uri()
    if uri:
        mlflow.set_tracking_uri(uri)


def get_model_uri(run_id: str) -> str:
    try:
        mlflow.get_run(run_id)
    except MlflowException as e:
        if getattr(e, 'error_code', None) == _RUN_NOT_FOUND:
            raise WrongRunId() from e
        raise

    artifacts = MlflowClient().list_artifacts(run_id)
    if not any(a.path == 'model' for a in artifacts):
        raise ModelNotFound()

    return f'runs:/{run_id}/model'


def load_model(model_uri: str = None, run_id: str = None) -> mlflow.pyfunc.PyFuncModel:
    """
    Downloads artifacts locally (if needed) and loads model as an MLflow PyFunc model.
    """
    if not model_uri:
        model_uri = get_model_uri(run_id)
    return mlflow.sklearn.load_model(model_uri)

