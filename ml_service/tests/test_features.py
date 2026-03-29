import pandas as pd
from ml_service.features import to_dataframe, validate_features
from ml_service.schemas import PredictRequest


def test_to_dataframe_basic():
    req = PredictRequest(
        age=30,
        workclass="Private",
        education="Bachelors"
    )
    df = to_dataframe(req)
    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] == 1
    assert "age" in df.columns


def test_to_dataframe_needed_columns():
    req = PredictRequest(age=25, education="HS-grad")
    df = to_dataframe(req, needed_columns=["age", "education"])
    assert list(df.columns) == ["age", "education"]


def test_validate_features_missing():
    req = PredictRequest(age=30)
    needed = ["age", "education", "hours.per.week"]
    missing = validate_features(req, needed)
    assert "education" in missing
    assert "hours.per.week" in missing


def test_validate_features_all_present():
    req = PredictRequest(**{
        "age": 30,
        "workclass": "Private",
        "fnlwgt": 100000,
        "education": "Bachelors",
        "education.num": 13,
        "marital.status": "Single",
        "occupation": "Tech",
        "relationship": "Not-in-family",
        "race": "White",
        "sex": "Male",
        "capital.gain": 0,
        "capital.loss": 0,
        "hours.per.week": 40,
        "native.country": "United-States"
    })
    needed = [
        "age", "workclass", "fnlwgt", "education", "education.num",
        "marital.status", "occupation", "relationship", "race", "sex",
        "capital.gain", "capital.loss", "hours.per.week", "native.country"
    ]
    missing = validate_features(req, needed)
    assert missing == []