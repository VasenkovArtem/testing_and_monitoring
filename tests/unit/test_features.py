import pytest
import pandas as pd

from ml_service.features import to_dataframe, FEATURE_COLUMNS
from ml_service.schemas import PredictRequest


class TestToDataframe:
    def test_to_dataframe_all_features(self):
        req = PredictRequest(
            age=30,
            workclass='Private',
            fnlwgt=100000,
            education='Bachelors',
            education_num=13,
            marital_status='Never-married',
            occupation='Tech-support',
            relationship='Not-in-family',
            race='White',
            sex='Male',
            capital_gain=0,
            capital_loss=0,
            hours_per_week=40,
            native_country='United-States'
        )
        
        df = to_dataframe(req)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert list(df.columns) == FEATURE_COLUMNS
        assert df['age'].iloc[0] == 30
        assert df['workclass'].iloc[0] == 'Private'

    def test_to_dataframe_with_subsample_columns(self):
        req = PredictRequest(age=25, education='Masters', hours_per_week=50)
        needed_columns = ['age', 'education', 'hours.per.week']
        
        df = to_dataframe(req, needed_columns=needed_columns)
        
        assert list(df.columns) == needed_columns
        assert len(df) == 1
        assert df['age'].iloc[0] == 25

    def test_to_dataframe_missing_values(self):
        req = PredictRequest(age=30, education='Bachelors')
        
        df = to_dataframe(req)
        
        assert df['age'].iloc[0] == 30
        assert pd.isna(df['workclass'].iloc[0])
        assert pd.isna(df['hours.per.week'].iloc[0])

    def test_to_dataframe_aliases(self):
        req = PredictRequest(**{'education.num': 10, 'capital.gain': 5000})
        
        df = to_dataframe(req, needed_columns=['education.num', 'capital.gain'])
        
        assert df['education.num'].iloc[0] == 10
        assert df['capital.gain'].iloc[0] == 5000
