"""
Data preprocessing utilities.
"""
import pandas as pd
import logging
from typing import List, Union, Any

from ml_service.schemas import PredictRequest

logger = logging.getLogger(__name__)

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


def to_dataframe(req: PredictRequest, needed_columns: Union[List[str], None] = None) -> pd.DataFrame:
    """
    Convert PredictRequest to pandas DataFrame with only needed columns.
    """
    # конвертируем numpy array в список
    if needed_columns is not None:
        if hasattr(needed_columns, 'tolist'):
            needed_columns = needed_columns.tolist()
        needed_columns = list(needed_columns)
    
    # только валидные колонки
    if needed_columns is not None:
        columns = [col for col in needed_columns if col in FEATURE_COLUMNS]
    else:
        columns = FEATURE_COLUMNS.copy()
    
    # значения из запроса
    row_data = {}
    for column in columns:
        attr_name = column.replace('.', '_')
        value = getattr(req, attr_name, None)
        row_data[column] = value
    
    return pd.DataFrame([row_data], columns=columns)