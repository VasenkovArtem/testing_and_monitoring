import pandas as pd

from ml_service.features import request_features_dict, to_dataframe
from ml_service.schemas import PredictRequest


def test_to_dataframe_subset_columns():
    req = PredictRequest(
        age=39,
        workclass='State-gov',
        fnlwgt=77516,
        education='Bachelors',
        education_num=13,
        marital_status='Never-married',
        occupation='Adm-clerical',
        relationship='Not-in-family',
        race='White',
        sex='Male',
        capital_gain=2174,
        capital_loss=0,
        hours_per_week=40,
        native_country='United-States',
    )
    needed = ['age', 'education.num', 'hours.per.week']
    df = to_dataframe(req, needed_columns=needed)
    assert list(df.columns) == needed
    assert df.shape == (1, 3)
    assert df.iloc[0]['age'] == 39


def test_request_features_dict():
    req = PredictRequest(age=30, fnlwgt=1000)
    d = request_features_dict(req, ['age', 'fnlwgt'])
    assert d == {'age': 30, 'fnlwgt': 1000}


def test_to_dataframe_full():
    req = PredictRequest()
    df = to_dataframe(req, needed_columns=['age'])
    assert isinstance(df, pd.DataFrame)
