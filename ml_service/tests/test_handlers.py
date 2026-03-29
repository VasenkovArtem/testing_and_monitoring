import importlib

import pytest
from fastapi.testclient import TestClient


def test_extra_field_rejected(client):
    r = client.post('/predict', json={'age': 30, 'fnlwgt': 1000, 'extra': 1})
    assert r.status_code == 422


def test_update_model_empty_run_id_422(client):
    r = client.post('/updateModel', json={'run_id': '   '})
    assert r.status_code == 422


def test_predict_missing_features_400(client):
    r = client.post('/predict', json={'age': 30})
    assert r.status_code == 400
    body = r.json()
    assert 'missing_features' in body


def test_health_ok_when_model_loaded(client):
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'ok'