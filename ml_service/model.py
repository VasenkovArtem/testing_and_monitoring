import threading
from typing import NamedTuple

from sklearn.pipeline import Pipeline

from ml_service.mlflow_utils import load_model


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
        model = load_model(run_id=run_id)
        with self.lock:
            self.data = ModelData(model=model, run_id=run_id)

    @property
    def features(self) -> list[str]:
        model = self.data.model
        if model is None:
            return []
        if hasattr(model, "feature_names_in_"):
            return list(model.feature_names_in_)
        if hasattr(model, "steps"):
            for _, step in model.steps:
                if hasattr(step, "feature_names_in_"):
                    return list(step.feature_names_in_)
        return []