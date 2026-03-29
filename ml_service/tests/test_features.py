import pytest

from ml_service.exceptions import MissingFeaturesError
from ml_service.features import to_dataframe, validate_features_for_predict
from ml_service.schemas import PredictRequest


def test_to_dataframe_builds_row():
    req = PredictRequest(age=30, fnlwgt=1000, workclass='Private')
    df = to_dataframe(req, needed_columns=['age', 'fnlwgt'])
    assert list(df.columns) == ['age', 'fnlwgt']
    assert df.iloc[0]['age'] == 30


def test_validate_features_ok():
    req = PredictRequest(age=30, fnlwgt=2000)
    validate_features_for_predict(req, ['age', 'fnlwgt'])


def test_validate_features_missing():
    req = PredictRequest(age=30, fnlwgt=None)
    with pytest.raises(MissingFeaturesError) as ei:
        validate_features_for_predict(req, ['age', 'fnlwgt'])
    assert 'fnlwgt' in ei.value.feature_names


def test_validate_empty_string_str_feature():
    req = PredictRequest(age=30, fnlwgt=1, workclass='')
    with pytest.raises(MissingFeaturesError):
        validate_features_for_predict(req, ['age', 'fnlwgt', 'workclass'])