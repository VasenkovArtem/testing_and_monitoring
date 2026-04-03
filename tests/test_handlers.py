import numpy as np

import ml_service.app as app_module
from ml_service.model import ModelLoadError


FULL_PAYLOAD = {
    'age': 39,
    'workclass': 'State-gov',
    'fnlwgt': 77516,
    'education': 'Bachelors',
    'education.num': 13,
    'marital.status': 'Never-married',
    'occupation': 'Adm-clerical',
    'relationship': 'Not-in-family',
    'race': 'White',
    'sex': 'Male',
    'capital.gain': 2174,
    'capital.loss': 0,
    'hours.per.week': 40,
    'native.country': 'United-States',
}


def test_predict_success(client):
    response = client.post('/predict', json=FULL_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body['prediction'] == 1
    assert body['probability'] == 0.8


def test_predict_returns_422_when_required_feature_is_missing(client):
    broken_payload = dict(FULL_PAYLOAD)
    broken_payload['occupation'] = None

    response = client.post('/predict', json=broken_payload)

    assert response.status_code == 422
    assert response.json()['detail']['missing_features'] == ['occupation']


def test_update_model_validates_run_id_format(client):
    response = client.post('/updateModel', json={'run_id': 'not-a-run-id'})

    assert response.status_code == 422


def test_update_model_returns_400_on_load_error(client, monkeypatch):
    previous_run_id = app_module.MODEL.get().run_id

    def _raise_model_error(*_args, **_kwargs):
        raise ModelLoadError('model not found in MLflow')

    monkeypatch.setattr(app_module.MODEL, 'set', _raise_model_error)
    response = client.post('/updateModel', json={'run_id': 'b' * 32})

    assert response.status_code == 400
    assert 'model not found' in response.json()['detail']
    assert app_module.MODEL.get().run_id == previous_run_id


def test_predict_returns_500_if_model_fails(client):
    class BrokenModel:
        feature_names_in_ = np.array(list(FULL_PAYLOAD.keys()))

        def predict_proba(self, _df):
            raise RuntimeError('boom')

    current_state = app_module.MODEL.get()
    app_module.MODEL.data = current_state._replace(model=BrokenModel(), features=tuple(FULL_PAYLOAD.keys()))
    response = client.post('/predict', json=FULL_PAYLOAD)

    assert response.status_code == 500
    assert 'Model inference failed' in response.json()['detail']
