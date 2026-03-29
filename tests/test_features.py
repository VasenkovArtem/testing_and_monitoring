import pytest
import pandas as pd
from ml_service.features import to_dataframe
from ml_service.schemas import PredictRequest

import warnings
warnings.filterwarnings("ignore")


class TestToDataframe:
    """Tests for data preprocessing functions."""

    def test_to_dataframe_all_columns(self):
        """Test conversion with all required columns."""
        request = PredictRequest(
            age=39, workclass="State-gov", fnlwgt=77516,
            education="Bachelors", education_num=13,
            marital_status="Never-married", occupation="Adm-clerical",
            relationship="Not-in-family", race="White", sex="Male",
            capital_gain=2174, capital_loss=0,
            hours_per_week=40, native_country="United-States"
        )
        needed_columns = ['age', 'workclass', 'fnlwgt']
        
        df = to_dataframe(request, needed_columns=needed_columns)
        
        assert df.shape == (1, 3)
        assert list(df.columns) == needed_columns
        assert df['age'].iloc[0] == 39
        assert df['workclass'].iloc[0] == "State-gov"

    def test_to_dataframe_with_dotted_columns(self):
        """Test conversion with columns containing dots (e.g., education.num)."""
        request = PredictRequest(
            age=39, workclass="State-gov", fnlwgt=77516,
            education="Bachelors", education_num=13,
            marital_status="Never-married", occupation="Adm-clerical",
            relationship="Not-in-family", race="White", sex="Male",
            capital_gain=2174, capital_loss=0,
            hours_per_week=40, native_country="United-States"
        )
        needed_columns = ['education.num', 'capital.gain', 'hours.per.week']
        
        df = to_dataframe(request, needed_columns=needed_columns)
        
        assert df.shape == (1, 3)
        assert 'education.num' in df.columns
        assert df['education.num'].iloc[0] == 13
        assert df['capital.gain'].iloc[0] == 2174

    def test_to_dataframe_with_none_values(self):
        """Test conversion when some fields are None."""
        request = PredictRequest(
            age=39, workclass="State-gov", fnlwgt=77516,
            education="Bachelors", education_num=13,
            marital_status="Never-married", occupation="Adm-clerical",
            relationship="Not-in-family", race="White", sex="Male",
            capital_gain=2174, capital_loss=0,
            hours_per_week=40, native_country=None
        )
        needed_columns = ['age', 'native.country']
        
        df = to_dataframe(request, needed_columns=needed_columns)
        
        assert df.shape == (1, 2)
        assert df['age'].iloc[0] == 39
        assert pd.isna(df['native.country'].iloc[0])

    def test_to_dataframe_empty_columns(self):
        """Test conversion with empty columns list."""
        request = PredictRequest(
            age=39, workclass="State-gov", fnlwgt=77516,
            education="Bachelors", education_num=13,
            marital_status="Never-married", occupation="Adm-clerical",
            relationship="Not-in-family", race="White", sex="Male",
            capital_gain=2174, capital_loss=0,
            hours_per_week=40, native_country="United-States"
        )
        
        df = to_dataframe(request, needed_columns=None)
        
        assert df.shape[1] > 0  # должен быть не пуст