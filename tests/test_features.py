from ml_service.features import get_missing_features, to_dataframe
from ml_service.schemas import PredictRequest


def build_request() -> PredictRequest:
    return PredictRequest(
        age=39,
        workclass='State-gov',
        fnlwgt=77516,
        education='Bachelors',
        education_num=13,
        marital_status='Never-married',
        occupation='Adm-clerical',
        relationship='Not-in-family',
        race='White',
        sex='Male',
        capital_gain=2174,
        capital_loss=0,
        hours_per_week=40,
        native_country='United-States',
    )


def test_to_dataframe_uses_requested_column_subset():
    request = build_request()

    frame = to_dataframe(
        request,
        needed_columns=['age', 'education.num', 'hours.per.week'],
    )

    assert list(frame.columns) == ['age', 'education.num', 'hours.per.week']
    assert frame.iloc[0]['age'] == 39
    assert frame.iloc[0]['education.num'] == 13
    assert frame.iloc[0]['hours.per.week'] == 40


def test_get_missing_features_returns_none_fields():
    request = build_request()
    request.relationship = None
    request.capital_loss = None

    missing = get_missing_features(
        request,
        needed_columns=['relationship', 'capital.loss', 'age'],
    )

    assert missing == ['relationship', 'capital.loss']
