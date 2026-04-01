import pandas as pd

from ml_service.schemas import PredictRequest


FEATURE_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education.num",
    "marital.status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital.gain",
    "capital.loss",
    "hours.per.week",
    "native.country",
]


def to_dataframe(req: PredictRequest, needed_columns: list[str] = None) -> pd.DataFrame:
    if needed_columns is not None:
        columns = [c for c in needed_columns if c in FEATURE_COLUMNS]
    else:
        columns = FEATURE_COLUMNS

    row = []
    for col in columns:
        attr = col.replace(".", "_")
        val = getattr(req, attr, None)
        row.append(val)

    return pd.DataFrame([row], columns=columns)