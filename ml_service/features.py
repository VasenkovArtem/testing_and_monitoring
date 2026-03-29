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
    if needed_columns is None:
        needed_columns = FEATURE_COLUMNS

    unknown_cols = set(needed_columns) - set(FEATURE_COLUMNS)
    if unknown_cols:
        raise ValueError(f"Unknown features: {unknown_cols}")

    row = []
    missing = []
    for col in needed_columns:
        attr = col.replace('.', '_')
        if not hasattr(req, attr) or getattr(req, attr) is None:
            missing.append(col)
        else:
            row.append(getattr(req, attr))

    if missing:
        raise KeyError(f"Missing features: {missing}")

    return pd.DataFrame([row], columns=needed_columns)
