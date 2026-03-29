from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ml_service.features import FEATURE_COLUMNS, to_dataframe
from ml_service.schemas import PredictRequest

SAMPLE_INPUT = {
    "age": 39,
    "workclass": "State-gov",
    "fnlwgt": 77516,
    "education": "Bachelors",
    "education.num": 13,
    "marital.status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital.gain": 2174,
    "capital.loss": 0,
    "hours.per.week": 40,
    "native.country": "United-States",
}


def _make_predict_request(**overrides):
    data = {**SAMPLE_INPUT, **overrides}
    return PredictRequest(**data)


def _make_mock_model(feature_names=None):
    """Create a mock sklearn pipeline."""
    mock_model = MagicMock()
    mock_model.predict_proba.return_value = np.array([[0.3, 0.7]])
    if feature_names is None:
        feature_names = np.array(["age", "education", "capital.gain"])
    mock_model.feature_names_in_ = feature_names
    mock_model.named_steps = {
        "classifier": MagicMock(__class__=type("RandomForestClassifier", (), {}))
    }
    return mock_model


class TestPreprocessing:
    def test_to_dataframe_all_columns(self):
        req = _make_predict_request()
        df = to_dataframe(req, needed_columns=FEATURE_COLUMNS)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert list(df.columns) == FEATURE_COLUMNS

    def test_to_dataframe_subset_columns(self):
        req = _make_predict_request()
        needed = ["age", "education", "capital.gain"]
        df = to_dataframe(req, needed_columns=needed)
        assert list(df.columns) == needed
        assert df["age"].iloc[0] == 39
        assert df["education"].iloc[0] == "Bachelors"
        assert df["capital.gain"].iloc[0] == 2174

    def test_to_dataframe_none_columns_uses_all(self):
        req = _make_predict_request()
        df = to_dataframe(req, needed_columns=None)
        assert list(df.columns) == FEATURE_COLUMNS

    def test_to_dataframe_ignores_unknown_columns(self):
        req = _make_predict_request()
        needed = ["age", "nonexistent_column"]
        df = to_dataframe(req, needed_columns=needed)
        assert "age" in df.columns
        assert "nonexistent_column" not in df.columns


class TestModelInference:
    def test_mock_model_predict_proba(self):
        model = _make_mock_model()
        df = pd.DataFrame(
            {"age": [39], "education": ["Bachelors"], "capital.gain": [2174]}
        )
        proba = model.predict_proba(df)
        assert proba.shape == (1, 2)
        assert 0 <= proba[0][1] <= 1

    def test_model_set_and_get(self):
        from ml_service.model import Model

        m = Model()
        mock_model = _make_mock_model()

        with patch("ml_service.model.load_model", return_value=mock_model):
            m.set(run_id="test_run_123")

        state = m.get()
        assert state.run_id == "test_run_123"
        assert state.model is mock_model

    def test_model_features_property(self):
        from ml_service.model import Model

        m = Model()
        mock_model = _make_mock_model(feature_names=np.array(["age", "sex"]))

        with patch("ml_service.model.load_model", return_value=mock_model):
            m.set(run_id="run_1")

        features = m.features
        assert list(features) == ["age", "sex"]


class TestHandlers:
    @pytest.fixture(autouse=True)
    def setup_client(self):
        mock_model = _make_mock_model()

        with patch("ml_service.model.load_model", return_value=mock_model):
            with patch("ml_service.app.configure_mlflow"):
                with patch(
                    "ml_service.app.config.default_run_id",
                    return_value="default_run",
                ):
                    from ml_service.app import MODEL

                    MODEL.set(run_id="default_run")

                    from ml_service.app import create_app
                    from ml_service.metrics import get_metrics_app

                    test_app = create_app()
                    test_app.mount("/metrics", get_metrics_app())
                    self.client = TestClient(test_app, raise_server_exceptions=False)
                    self.MODEL = MODEL
                    yield

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "run_id" in data

    def test_predict_success(self):
        resp = self.client.post("/predict", json=SAMPLE_INPUT)
        assert resp.status_code == 200
        data = resp.json()
        assert "prediction" in data
        assert "probability" in data
        assert data["prediction"] in [0, 1]
        assert 0 <= data["probability"] <= 1

    def test_predict_missing_required_features(self):
        partial_input = {"age": 39}
        resp = self.client.post("/predict", json=partial_input)
        assert resp.status_code == 400
        assert "Missing required features" in resp.json()["detail"]

    def test_update_model_invalid_run_id(self):
        with patch(
            "ml_service.model.load_model",
            side_effect=Exception("Model not found"),
        ):
            resp = self.client.post("/updateModel", json={"run_id": "nonexistent_run"})
        assert resp.status_code == 400
        assert "Failed to load model" in resp.json()["detail"]

    def test_update_model_empty_run_id(self):
        resp = self.client.post("/updateModel", json={"run_id": ""})
        assert resp.status_code == 400

    def test_update_model_success(self):
        new_mock = _make_mock_model()
        with patch("ml_service.model.load_model", return_value=new_mock):
            resp = self.client.post("/updateModel", json={"run_id": "new_run_123"})
        assert resp.status_code == 200
        assert resp.json()["run_id"] == "new_run_123"

    def test_predict_invalid_json(self):
        resp = self.client.post(
            "/predict",
            content="not json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422

    def test_metrics_endpoint(self):
        resp = self.client.get("/metrics")
        assert resp.status_code == 200
        body = resp.text
        assert "http_requests_total" in body


class TestE2E:
    def test_full_predict_flow(self):
        mock_model = _make_mock_model()

        with patch("ml_service.model.load_model", return_value=mock_model):
            with patch("ml_service.app.configure_mlflow"):
                with patch(
                    "ml_service.app.config.default_run_id",
                    return_value="e2e_run",
                ):
                    from ml_service.app import MODEL

                    MODEL.set(run_id="e2e_run")

                    from ml_service.app import create_app

                    test_app = create_app()
                    client = TestClient(test_app, raise_server_exceptions=False)

                    # Health check
                    resp = client.get("/health")
                    assert resp.status_code == 200

                    # Predict
                    resp = client.post("/predict", json=SAMPLE_INPUT)
                    assert resp.status_code == 200
                    data = resp.json()
                    assert data["prediction"] == 1
                    assert abs(data["probability"] - 0.7) < 1e-6

                    new_mock = _make_mock_model()
                    new_mock.predict_proba.return_value = np.array([[0.8, 0.2]])

        with patch("ml_service.model.load_model", return_value=new_mock):
            from ml_service.app import MODEL

            MODEL.set(run_id="new_run")
            resp = client.post("/updateModel", json={"run_id": "new_run"})
            assert resp.status_code == 200

            resp = client.post("/predict", json=SAMPLE_INPUT)
            assert resp.status_code == 200
            data = resp.json()
            assert data["prediction"] == 0
