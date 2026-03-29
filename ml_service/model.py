from __future__ import annotations

import threading
from typing import NamedTuple, Optional

from ml_service.mlflow_utils import load_model


class ModelData(NamedTuple):
    model: Optional[object] = None
    run_id: Optional[str] = None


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
        model = load_model(run_id=run_id)
        with self.lock:
            self.data = ModelData(model=model, run_id=run_id)

    @property
    def features(self):
        with self.lock:
            if self.data.model is None:
                return []
            return self.data.model.feature_names_in_
