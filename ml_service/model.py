import threading
from typing import NamedTuple

from sklearn.pipeline import Pipeline

from ml_service.exceptions import ModelLoadError
from ml_service.mlflow_utils import load_model


class ModelData(NamedTuple):
    model: Pipeline | None
    run_id: str | None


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
        rid = (run_id or '').strip()
        if not rid:
            raise ValueError('run_id must be a non-empty string')
        try:
            loaded = load_model(run_id=rid)
        except Exception as e:
            raise ModelLoadError(str(e)) from e
        with self.lock:
            self.data = ModelData(model=loaded, run_id=rid)

    @property
    def features(self) -> list[str]:
        if self.data.model is None:
            raise RuntimeError('Model is not loaded')
        names = getattr(self.data.model, 'feature_names_in_', None)
        if names is None:
            raise RuntimeError('Loaded model has no feature_names_in_')
        return [str(x) for x in names]
