import pytest
import pandas as pd
from ml_service.features import to_dataframe


# ===== Успешный кейс =====
def test_to_dataframe_success():
    class Req:
        age = 30
        workclass = "Private"
        fnlwgt = 1
        education = "Bachelors"
        education_num = 13
        marital_status = "Single"
        occupation = "IT"
        relationship = "Not-in-family"
        race = "White"
        sex = "Male"
        capital_gain = 0
        capital_loss = 0
        hours_per_week = 40
        native_country = "US"

    df = to_dataframe(Req())

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (1, 14)


# ===== Отсутствующие фичи =====
def test_to_dataframe_missing_feature():
    class Req:
        age = 30

    with pytest.raises(KeyError):
        to_dataframe(Req())


# ===== Неизвестная колонка =====
def test_to_dataframe_unknown_feature():
    class Req:
        age = 30

    with pytest.raises(ValueError):
        to_dataframe(Req(), needed_columns=["age", "unknown"])


# ===== None значение =====
def test_to_dataframe_none_value():
    class Req:
        age = None

    with pytest.raises(KeyError):
        to_dataframe(Req(), needed_columns=["age"])

