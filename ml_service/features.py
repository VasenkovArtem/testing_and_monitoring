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


def to_dataframe(req: PredictRequest, needed_columns: list[str] | None = None) -> pd.DataFrame:
    columns = (
        [column for column in needed_columns if column in FEATURE_COLUMNS]
        if needed_columns is not None
        else FEATURE_COLUMNS
    )
    row = [getattr(req, column.replace('.', '_')) for column in columns]
    return pd.DataFrame([row], columns=columns)


def request_features_dict(req: PredictRequest, columns: list[str]) -> dict[str, object]:
    out: dict[str, object] = {}
    for column in columns:
        attr = column.replace('.', '_')
        out[attr] = getattr(req, attr)
    return out
