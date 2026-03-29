import pytest
from pydantic import ValidationError

from ml_service.schemas import PredictRequest, PredictResponse, UpdateModelRequest


class TestPredictRequest:
    def test_predict_request_with_aliases(self):
        data = {
            'age': 25,
            'education.num': 13,
            'marital.status': 'Married',
            'capital.gain': 5000
        }
        req = PredictRequest(**data)
        
        assert req.age == 25
        assert req.education_num == 13
        assert req.marital_status == 'Married'
        assert req.capital_gain == 5000

    def test_predict_request_invalid_type(self):
        with pytest.raises(ValidationError):
            PredictRequest(age='not_a_number')

    def test_predict_request_none_values(self):
        req = PredictRequest(age=None, workclass=None)
        assert req.age is None
        assert req.workclass is None


class TestPredictResponse:
    def test_predict_response_valid(self):
        resp = PredictResponse(prediction=1, probability=0.85)
        assert resp.prediction == 1
        assert resp.probability == 0.85

    def test_predict_response_invalid(self):
        with pytest.raises(ValidationError):
            PredictResponse(prediction='invalid')


class TestUpdateModelRequest:
    def test_update_model_request_valid(self):
        req = UpdateModelRequest(run_id='abc123')
        assert req.run_id == 'abc123'

    def test_update_model_request_missing_run_id(self):
        with pytest.raises(ValidationError):
            UpdateModelRequest()
