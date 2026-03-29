import pytest
from fastapi import HTTPException

from ml_service.schemas import PredictRequest
from ml_service.validation import ensure_required_features, validate_run_id


def test_validate_run_id_accepts_uuid():
    rid = '01234567-89ab-cdef-0123-456789abcdef'
    assert validate_run_id(rid) == rid


def test_validate_run_id_rejects_empty():
    with pytest.raises(HTTPException) as e:
        validate_run_id('  ')
    assert e.value.status_code == 422


def test_validate_run_id_rejects_garbage():
    with pytest.raises(HTTPException) as e:
        validate_run_id('not-a-valid-id!!!')
    assert e.value.status_code == 422


def test_ensure_required_features_detects_missing():
    req = PredictRequest(age=30)
    with pytest.raises(HTTPException) as e:
        ensure_required_features(req, ['age', 'fnlwgt'])
    assert e.value.status_code == 422
    assert 'fnlwgt' in str(e.value.detail)
