import pandas as pd

from ml_service.schemas import PredictRequest


FEATURE_COLUMNS = [
    'age',
    'workclass',
    'fnlwgt',
    'education',
    'education.num',
    'marital.status',
    'occupation',
    'relationship',
    'race',
    'sex',
    'capital.gain',
    'capital.loss',
    'hours.per.week',
    'native.country',
]


def to_dataframe(req: PredictRequest, needed_columns: list[str] = None) -> pd.DataFrame:
    columns = [
        column for column in needed_columns if column in FEATURE_COLUMNS
    ] if needed_columns is not None else FEATURE_COLUMNS
    row = [getattr(req, column.replace('.', '_')) for column in columns]
    return pd.DataFrame([row], columns=columns)


def request_to_feature_dict(req: PredictRequest) -> dict[str, object]:
    if hasattr(req, 'model_dump'):
        return req.model_dump(by_alias=True)
    return req.dict(by_alias=True)


def get_missing_features(req: PredictRequest, needed_columns: list[str]) -> list[str]:
    payload = request_to_feature_dict(req)
    return [feature for feature in needed_columns if payload.get(feature) is None]
