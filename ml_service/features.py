import pandas as pd

from ml_service.schemas import PredictRequest
from ml_service.exceptions import MissingFeaturesError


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


# def to_dataframe(req: PredictRequest, needed_columns: list[str] = None) -> pd.DataFrame:
#     columns = [
#         column for column in needed_columns if column in FEATURE_COLUMNS
#     ] if needed_columns is not None else FEATURE_COLUMNS
#     row = [getattr(req, column.replace('.', '_')) for column in columns]
#     return pd.DataFrame([row], columns=columns)

def _attr_for_column(column: str) -> str:
    return column.replace('.', '_')


def _value_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == '':
        return True
    return False


def validate_features_for_predict(req: PredictRequest, model_feature_names: list[str]) -> None:
    missing: list[str] = []
    for column in model_feature_names:
        attr = _attr_for_column(column)
        value = getattr(req, attr, None)
        if _value_missing(value):
            missing.append(column)
    if missing:
        raise MissingFeaturesError(missing)



def to_dataframe(req: PredictRequest, needed_columns: list[str] | None = None) -> pd.DataFrame:
    columns = (
        [c for c in needed_columns if c in FEATURE_COLUMNS]
        if needed_columns is not None
        else FEATURE_COLUMNS
    )
    row = [getattr(req, _attr_for_column(column)) for column in columns]
    return pd.DataFrame([row], columns=columns)