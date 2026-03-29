import pytest
import pandas as pd
import numpy as np
from contextlib import ExitStack
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient


VALID_FEATURES = {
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

ALL_FEATURE_NAMES = list(VALID_FEATURES.keys())


def make_mock_model(probability=0.3, feature_names=None):
    if feature_names is None:
        feature_names = ALL_FEATURE_NAMES
    mock = MagicMock()
    mock.predict_proba.return_value = np.array([[1 - probability, probability]])
    mock.feature_names_in_ = np.array(feature_names)
    mock.steps = [("clf", mock)]
    return mock


def make_mock_container(mock_model=None, run_id="run-test", set_side_effect=None):
    from ml_service.model import ModelData
    c = MagicMock()
    c.get.return_value = ModelData(model=mock_model, run_id=run_id)
    c.features = list(mock_model.feature_names_in_) if mock_model is not None else []
    if set_side_effect is not None:
        c.set.side_effect = set_side_effect
    return c


class _PatchedClient:
    """
    Держит патчи активными на всё время жизни клиента.
    Использование:
        with _PatchedClient(container) as client:
            resp = client.get("/health")
    """
    def __init__(self, mock_container):
        self._mock_container = mock_container
        self._stack = ExitStack()
        self.client = None

    def __enter__(self):
        import ml_service.app as app_module
        stack = self._stack.__enter__()
        stack.enter_context(patch.object(app_module, "MODEL", self._mock_container))
        stack.enter_context(patch.object(app_module, "configure_mlflow"))
        stack.enter_context(patch.object(app_module, "update_model_info"))
        stack.enter_context(
            patch.object(app_module.config, "default_run_id", return_value="run-test")
        )
        import ml_service.app as app_module2
        self.client = TestClient(app_module2.app, raise_server_exceptions=False)
        return self.client

    def __exit__(self, *args):
        self._stack.__exit__(*args)


# ---------------------------------------------------------------------------
# TestToDataframe
# ---------------------------------------------------------------------------

class TestToDataframe:
    def test_all_features_present(self):
        from ml_service.schemas import PredictRequest
        from ml_service.features import to_dataframe, FEATURE_COLUMNS

        req = PredictRequest.model_validate(VALID_FEATURES)
        df = to_dataframe(req)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert list(df.columns) == FEATURE_COLUMNS

    def test_needed_columns_subset(self):
        from ml_service.schemas import PredictRequest
        from ml_service.features import to_dataframe

        req = PredictRequest.model_validate(VALID_FEATURES)
        needed = ["age", "education.num", "hours.per.week"]
        df = to_dataframe(req, needed_columns=needed)

        assert list(df.columns) == needed
        assert df["age"].iloc[0] == 39

    def test_none_values_handled(self):
        from ml_service.schemas import PredictRequest
        from ml_service.features import to_dataframe

        req = PredictRequest()
        df = to_dataframe(req, needed_columns=["age", "education.num"])

        assert df["age"].iloc[0] is None
        assert df["education.num"].iloc[0] is None

    def test_dot_to_underscore_mapping(self):
        from ml_service.schemas import PredictRequest
        from ml_service.features import to_dataframe

        req = PredictRequest.model_validate({
            "education.num": 13,
            "hours.per.week": 40,
        })
        df = to_dataframe(req, needed_columns=["education.num", "hours.per.week"])

        assert df["education.num"].iloc[0] == 13
        assert df["hours.per.week"].iloc[0] == 40

    def test_unknown_needed_columns_ignored(self):
        from ml_service.schemas import PredictRequest
        from ml_service.features import to_dataframe

        req = PredictRequest(age=25)
        df = to_dataframe(req, needed_columns=["age", "nonexistent_col"])

        assert "age" in df.columns
        assert "nonexistent_col" not in df.columns


# ---------------------------------------------------------------------------
# TestModelContainer
# ---------------------------------------------------------------------------

class TestModelContainer:
    def test_initial_state_is_none(self):
        from ml_service.model import Model
        m = Model()
        assert m.get().model is None
        assert m.get().run_id is None

    def test_set_updates_model(self):
        from ml_service.model import Model
        mock_model = make_mock_model()
        m = Model()
        with patch("ml_service.model.load_model", return_value=mock_model):
            m.set(run_id="abc123")
        assert m.get().model is mock_model
        assert m.get().run_id == "abc123"

    def test_features_from_model(self):
        from ml_service.model import Model
        mock_model = make_mock_model(feature_names=["age", "sex"])
        m = Model()
        with patch("ml_service.model.load_model", return_value=mock_model):
            m.set(run_id="abc123")
        assert m.features == ["age", "sex"]

    def test_features_empty_when_no_model(self):
        from ml_service.model import Model
        assert Model().features == []

    def test_set_raises_propagates(self):
        from ml_service.model import Model
        m = Model()
        with patch("ml_service.model.load_model", side_effect=RuntimeError("down")):
            with pytest.raises(RuntimeError, match="down"):
                m.set(run_id="bad")


# ---------------------------------------------------------------------------
# TestHealthEndpoint
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_ok(self):
        container = make_mock_container(mock_model=make_mock_model(), run_id="run-abc")
        with _PatchedClient(container) as client:
            resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_health_503_when_no_model(self):
        container = make_mock_container(mock_model=None, run_id=None)
        with _PatchedClient(container) as client:
            resp = client.get("/health")
        assert resp.status_code == 503


# ---------------------------------------------------------------------------
# TestPredictEndpoint
# ---------------------------------------------------------------------------

class TestPredictEndpoint:
    def test_predict_returns_class_0(self):
        with _PatchedClient(make_mock_container(make_mock_model(probability=0.2))) as client:
            resp = client.post("/predict", json=VALID_FEATURES)
        assert resp.status_code == 200
        assert resp.json()["prediction"] == 0
        assert abs(resp.json()["probability"] - 0.2) < 1e-5

    def test_predict_returns_class_1(self):
        with _PatchedClient(make_mock_container(make_mock_model(probability=0.8))) as client:
            resp = client.post("/predict", json=VALID_FEATURES)
        assert resp.status_code == 200
        assert resp.json()["prediction"] == 1

    def test_predict_probability_boundary(self):
        with _PatchedClient(make_mock_container(make_mock_model(probability=0.5))) as client:
            resp = client.post("/predict", json=VALID_FEATURES)
        assert resp.status_code == 200
        assert resp.json()["prediction"] == 1

    def test_predict_no_model_returns_503(self):
        with _PatchedClient(make_mock_container(mock_model=None)) as client:
            resp = client.post("/predict", json=VALID_FEATURES)
        assert resp.status_code == 503

    def test_predict_empty_body(self):
        with _PatchedClient(make_mock_container(make_mock_model())) as client:
            resp = client.post("/predict", json={})
        assert resp.status_code in (200, 422)

    def test_predict_invalid_field_type(self):
        with _PatchedClient(make_mock_container(make_mock_model())) as client:
            resp = client.post("/predict", json={**VALID_FEATURES, "age": "not-an-int"})
        assert resp.status_code == 422

    def test_predict_extra_fields_ignored(self):
        with _PatchedClient(make_mock_container(make_mock_model(probability=0.3))) as client:
            resp = client.post("/predict", json={**VALID_FEATURES, "extra": "val"})
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# TestUpdateModelEndpoint
# ---------------------------------------------------------------------------

class TestUpdateModelEndpoint:
    def test_update_model_success(self):
        container = make_mock_container(make_mock_model(), run_id="old")
        with _PatchedClient(container) as client:
            resp = client.post("/updateModel", json={"run_id": "new-run-123"})
        assert resp.status_code == 200
        assert resp.json()["run_id"] == "new-run-123"

    def test_update_model_invalid_run_id(self):
        import mlflow.exceptions
        container = make_mock_container(
            make_mock_model(),
            set_side_effect=mlflow.exceptions.MlflowException("not found"),
        )
        with _PatchedClient(container) as client:
            resp = client.post("/updateModel", json={"run_id": "nonexistent"})
        assert resp.status_code == 404

    def test_update_model_empty_run_id(self):
        with _PatchedClient(make_mock_container(make_mock_model())) as client:
            resp = client.post("/updateModel", json={"run_id": ""})
        assert resp.status_code == 422

    def test_update_model_missing_run_id(self):
        with _PatchedClient(make_mock_container(make_mock_model())) as client:
            resp = client.post("/updateModel", json={})
        assert resp.status_code == 422

    def test_update_model_server_error(self):
        container = make_mock_container(
            make_mock_model(),
            set_side_effect=RuntimeError("connection failed"),
        )
        with _PatchedClient(container) as client:
            resp = client.post("/updateModel", json={"run_id": "some-run"})
        assert resp.status_code == 500


# ---------------------------------------------------------------------------
# TestMetricsEndpoint
# ---------------------------------------------------------------------------

class TestMetricsEndpoint:
    def test_metrics_endpoint_returns_text(self):
        with _PatchedClient(make_mock_container(make_mock_model())) as client:
            resp = client.get("/metrics")
        assert resp.status_code == 200
        assert "http_requests_total" in resp.text