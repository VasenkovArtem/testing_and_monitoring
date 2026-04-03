FULL_PAYLOAD = {
    'age': 39,
    'workclass': 'State-gov',
    'fnlwgt': 77516,
    'education': 'Bachelors',
    'education.num': 13,
    'marital.status': 'Never-married',
    'occupation': 'Adm-clerical',
    'relationship': 'Not-in-family',
    'race': 'White',
    'sex': 'Male',
    'capital.gain': 2174,
    'capital.loss': 0,
    'hours.per.week': 40,
    'native.country': 'United-States',
}


def test_service_starts_and_serves_prediction(client):
    health = client.get('/health')
    assert health.status_code == 200
    assert health.json()['status'] == 'ok'
    assert health.json()['run_id'] == 'a' * 32

    predict = client.post('/predict', json=FULL_PAYLOAD)
    assert predict.status_code == 200
    assert 'prediction' in predict.json()
    assert 'probability' in predict.json()


def test_metrics_endpoint_exposes_prometheus_metrics(client):
    client.post('/predict', json=FULL_PAYLOAD)
    metrics = client.get('/metrics')

    assert metrics.status_code == 200
    assert 'ml_service_requests_total' in metrics.text
    assert 'ml_service_inference_latency_seconds' in metrics.text
