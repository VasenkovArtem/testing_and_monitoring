import importlib

import pytest
from fastapi.testclient import TestClient


def _fake_load_model(run_id: str | None = None, model_uri: str | None = None):
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    X = pd.DataFrame({'age': [25, 30], 'fnlwgt': [1000, 2000]})
    y = [0, 1]
    pipe = Pipeline([('lr', LogisticRegression())])
    pipe.fit(X, y)
    return pipe


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv('MLFLOW_TRACKING_URI', 'http://158.160.2.37:5000')
    monkeypatch.setenv('DEFAULT_RUN_ID', 'dummy_run')
    monkeypatch.setattr('ml_service.model.load_model', _fake_load_model)
    monkeypatch.setattr('ml_service.mlflow_utils.load_model', _fake_load_model)
    monkeypatch.setattr('ml_service.mlflow_utils.configure_mlflow', lambda: None)

    import ml_service.app as app_module

    importlib.reload(app_module)
    with TestClient(app_module.app) as tc:
        yield tc