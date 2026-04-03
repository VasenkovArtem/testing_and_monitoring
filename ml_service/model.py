import threading
import re
from typing import NamedTuple

from sklearn.pipeline import Pipeline

from ml_service.mlflow_utils import load_model


class ModelData(NamedTuple):
    model: Pipeline | None
    run_id: str | None
    features: tuple[str, ...]
    model_type: str | None


class ModelLoadError(Exception):
    """Raised when a model cannot be loaded from MLflow."""


class Model:
    """
    Thread-safe container for the currently active model.
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.data = ModelData(model=None, run_id=None, features=(), model_type=None)

    def get(self) -> ModelData:
        with self.lock:
            return self.data

    def set(self, run_id: str) -> None:
        if not run_id:
            raise ModelLoadError('run_id must not be empty')
        if not re.fullmatch(r'[0-9a-f]{32}', run_id):
            raise ModelLoadError('run_id must match pattern [0-9a-f]{32}')
        try:
            model = load_model(run_id=run_id)
        except Exception as error:
            raise ModelLoadError(f'Failed to load model for run_id={run_id}: {error}') from error

        features = tuple(getattr(model, 'feature_names_in_', []))
        model_type = type(model).__name__
        if hasattr(model, 'steps') and model.steps:
            model_type = type(model.steps[-1][1]).__name__

        with self.lock:
            self.data = ModelData(
                model=model,
                run_id=run_id,
                features=features,
                model_type=model_type,
            )

    @property
    def features(self) -> list[str]:
        with self.lock:
            return list(self.data.features)
