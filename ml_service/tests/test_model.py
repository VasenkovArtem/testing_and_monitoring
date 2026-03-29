import pytest
from ml_service.model import Model


def test_model_load_invalid_run_id():
    model = Model()
    with pytest.raises(Exception):
        model.set(run_id="invalid_run_id")