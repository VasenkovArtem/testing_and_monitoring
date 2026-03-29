import threading
from typing import Any, NamedTuple

from sklearn.pipeline import Pipeline

from ml_service import mlflow_utils


class ModelData(NamedTuple):
    model: Pipeline | None
    run_id: str | None


class Model:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.data = ModelData(model=None, run_id=None)

    def get(self) -> ModelData:
        with self.lock:
            return self.data

    def set(self, run_id: str) -> None:
        model = mlflow_utils.load_model(run_id=run_id)
        with self.lock:
            self.data = ModelData(model=model, run_id=run_id)

    def inference_snapshot(self) -> tuple[Any, list[str], str | None]:
        with self.lock:
            m = self.data.model
            rid = self.data.run_id
        if m is None:
            return None, [], rid
        names = getattr(m, 'feature_names_in_', None)
        if names is not None:
            return m, [str(x) for x in list(names)], rid
        inner = getattr(m, '_final_estimator', m)
        names = getattr(inner, 'feature_names_in_', None)
        if names is not None:
            return m, [str(x) for x in list(names)], rid
        return m, [], rid

    @property
    def features(self) -> list[str]:
        _, cols, _ = self.inference_snapshot()
        return cols
