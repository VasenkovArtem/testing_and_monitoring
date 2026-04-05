from __future__ import annotations

from typing import Any, Mapping

import pandas as pd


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


NUMERIC_FEATURES = {
    'age',
    'fnlwgt',
    'education.num',
    'capital.gain',
    'capital.loss',
    'hours.per.week',
}


def to_dataframe(
    features: Mapping[str, Any],
    needed_columns: list[str] | None = None,
) -> pd.DataFrame:
    columns = list(needed_columns) if needed_columns is not None else FEATURE_COLUMNS

    row: list[Any] = []
    for column in columns:
        if column in features:
            value = features[column]
        else:
            alias = column.replace('.', '_')
            if alias not in features:
                raise ValueError(f"Missing required feature: '{column}'")
            value = features[alias]

        if column in NUMERIC_FEATURES:
            if value is None or isinstance(value, bool):
                raise TypeError(f"Invalid numeric value for '{column}'")
            try:
                row.append(float(value))
            except (TypeError, ValueError) as e:
                raise TypeError(f"Invalid numeric value for '{column}'") from e
        else:
            if value is None:
                raise TypeError(f"Missing categorical value for '{column}'")
            if isinstance(value, (dict, list, tuple, set)):
                raise TypeError(f"Invalid categorical value for '{column}'")
            row.append(str(value))

    return pd.DataFrame([row], columns=columns)
