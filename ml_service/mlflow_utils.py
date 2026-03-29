import logging
import mlflow
from mlflow.exceptions import MlflowException

from ml_service import config

logger = logging.getLogger(__name__)


def configure_mlflow() -> None:
    uri = config.tracking_uri()
    if uri:
        mlflow.set_tracking_uri(uri)


def get_model_uri(run_id: str) -> str:
    return f'runs:/{run_id}/model'


def load_model(model_uri: str = None, run_id: str = None) -> mlflow.pyfunc.PyFuncModel:
    """
    Downloads artifacts locally (if needed) and loads model as an MLflow PyFunc model.
    """
    if not model_uri:
        model_uri = get_model_uri(run_id)
    
    try:
        logger.info(f"Attempting to load model from: {model_uri}")
        model = mlflow.sklearn.load_model(model_uri)
        logger.info("Model loaded successfully")
        return model
    except MlflowException as e:
        logger.error(f"MLflow error while loading model: {e}")
        raise e
    except Exception as e:
        logger.error(f"Unexpected error while loading model: {e}")
        raise e