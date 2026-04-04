"""
Thread-safe model container.
"""
import threading
import logging
from typing import NamedTuple, List, Union

from sklearn.pipeline import Pipeline
from mlflow.exceptions import MlflowException

from ml_service.mlflow_utils import load_model

logger = logging.getLogger(__name__)


class ModelData(NamedTuple):
    model: Union[Pipeline, None]
    run_id: Union[str, None]


class ModelLoadingError(Exception):
    """Raised when model loading fails."""
    pass


class Model:
    """
    Thread-safe container for the currently active model.
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.data = ModelData(model=None, run_id=None)

    def get(self) -> ModelData:
        with self.lock:
            return self.data

    def set(self, run_id: str) -> None:
        try:
            model = load_model(run_id=run_id)
            if not hasattr(model, 'feature_names_in_'):
                logger.warning(f"Model {run_id} does not have feature_names_in_ attribute")
            
            with self.lock:
                self.data = ModelData(model=model, run_id=run_id)
            logger.info(f"Model updated successfully to run_id: {run_id}")
            
        except MlflowException as e:
            logger.error(f"MLflow error loading model {run_id}: {e}")
            raise ModelLoadingError(f"Invalid run_id or artifact missing: {str(e)}")
        except Exception as e:
            logger.error(f"Unexpected error loading model {run_id}: {e}")
            raise ModelLoadingError(f"Internal error loading model: {str(e)}")

    @property
    def features(self) -> List[str]:
        """Returns list of feature names required by the model."""
        with self.lock:
            if self.data.model is None:
                return []
            
            features = getattr(self.data.model, 'feature_names_in_', [])
            
            if features is None:
                return []
            
            if hasattr(features, 'tolist'):
                return features.tolist()
            
            return list(features)