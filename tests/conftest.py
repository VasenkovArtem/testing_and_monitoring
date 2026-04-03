import numpy as np
import pytest
from fastapi.testclient import TestClient

import ml_service.app as app_module
import ml_service.model as model_module


class DummyModel:
    feature_names_in_ = np.array(
        [
            'age',
            'workclass',
            'fnlwgt',
            'education',
            'education.num',
            'marital.status',
            'occupation',
            'relationship',
            'race',
            'sex',
            'capital.gain',
            'capital.loss',
            'hours.per.week',
            'native.country',
        ],
    )

    def predict_proba(self, _df):
        return np.array([[0.2, 0.8]])


@pytest.fixture
def test_app(monkeypatch):
    monkeypatch.setattr(app_module, 'configure_mlflow', lambda: None)
    monkeypatch.setattr(app_module.config, 'default_run_id', lambda: 'a' * 32)
    monkeypatch.setattr(app_module.config, 'evidently_url', lambda: None)
    monkeypatch.setattr(app_module.config, 'evidently_project_id', lambda: None)
    monkeypatch.setattr(model_module, 'load_model', lambda run_id=None, model_uri=None: DummyModel())

    app_module.MODEL = model_module.Model()
    app_module.DRIFT_MONITOR = app_module.DriftMonitor(max_buffer_size=1000)
    return app_module.create_app()


@pytest.fixture
def client(test_app):
    with TestClient(test_app) as api_client:
        yield api_client
