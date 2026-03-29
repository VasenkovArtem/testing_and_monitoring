import pytest
from unittest.mock import Mock, patch
from fastapi.testclient import TestClient

from ml_service.app import create_app
from ml_service.model import Model, ModelData
from ml_service.schemas import PredictRequest

import warnings
warnings.filterwarnings("ignore")


@pytest.fixture
def client():
    """
    Creates a TestClient for the FastAPI application.
    """
    app = create_app()
    with TestClient(app) as client:
        yield client


@pytest.fixture
def mock_model():
    """
    Creates a mock sklearn pipeline model for testing.
    """
    mock = Mock()
    mock.feature_names_in_ = [
        'age', 'workclass', 'fnlwgt', 'education', 'education.num',
        'marital.status', 'occupation', 'relationship', 'race', 'sex',
        'capital.gain', 'capital.loss', 'hours.per.week', 'native.country'
    ]
    mock.predict_proba.return_value = [[0.3, 0.7]]
    return mock


@pytest.fixture
def mock_model_container(mock_model):
    """
    Creates a mock Model container with loaded model.
    """
    container = Model()
    container.data = ModelData(model=mock_model, run_id="test_run_id_123")
    return container


@pytest.fixture
def valid_predict_request():
    """
    Creates a valid prediction request with all required fields.
    """
    return PredictRequest(
        age=39,
        workclass="State-gov",
        fnlwgt=77516,
        education="Bachelors",
        education_num=13,
        marital_status="Never-married",
        occupation="Adm-clerical",
        relationship="Not-in-family",
        race="White",
        sex="Male",
        capital_gain=2174,
        capital_loss=0,
        hours_per_week=40,
        native_country="United-States"
    )


@pytest.fixture
def partial_predict_request():
    """
    Creates a partial prediction request with missing fields.
    """
    return PredictRequest(
        age=39,
        workclass="State-gov",
        fnlwgt=77516,
        education="Bachelors",
        education_num=13,
        marital_status="Never-married",
        occupation="Adm-clerical",
        relationship="Not-in-family",
        race="White",
        sex="Male",
        capital_gain=2174,
        capital_loss=0,
        hours_per_week=40,
        native_country=None  # Missing field
    )