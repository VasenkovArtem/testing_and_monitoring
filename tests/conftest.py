import os
from unittest.mock import MagicMock

import pytest


@pytest.fixture(autouse=True)
def env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('MLFLOW_TRACKING_URI', os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000'))
    monkeypatch.setenv(
        'DEFAULT_RUN_ID',
        os.getenv('DEFAULT_RUN_ID', '01234567-89ab-cdef-0123-456789abcdef'),
    )
    monkeypatch.setenv('EVIDENTLY_URL', '')
    monkeypatch.setenv('EVIDENTLY_PROJECT_ID', '')


@pytest.fixture
def fake_model():
    m = MagicMock()
    m.feature_names_in_ = [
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
    ]
    m.predict_proba.return_value = [[0.15, 0.85]]

    class _Est:
        pass

    m._final_estimator = _Est()
    return m


@pytest.fixture
def mock_load_model(monkeypatch: pytest.MonkeyPatch, fake_model: MagicMock):
    def _load(model_uri: str | None = None, run_id: str | None = None):
        return fake_model

    monkeypatch.setattr('ml_service.mlflow_utils.load_model', _load)
