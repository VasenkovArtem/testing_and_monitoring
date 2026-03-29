from unittest.mock import patch

import pytest

from ml_service.exceptions import ModelLoadError
from ml_service.model import Model


def test_set_keeps_old_model_on_load_failure():
    m = Model()

    class Dummy:
        feature_names_in_ = ['a']

    with patch('ml_service.model.load_model', return_value=Dummy()):
        m.set('run-1')
    assert m.get().run_id == 'run-1'

    with patch('ml_service.model.load_model', side_effect=RuntimeError('mlflow down')):
        with pytest.raises(ModelLoadError):
            m.set('run-bad')
    assert m.get().run_id == 'run-1'


def test_set_rejects_blank_run_id():
    m = Model()
    with pytest.raises(ValueError, match='non-empty'):
        m.set('   ')