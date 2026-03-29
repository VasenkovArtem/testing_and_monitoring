def test_predict_e2e(client):
    r = client.post(
        '/predict',
        json={
            'age': 30,
            'fnlwgt': 1500,
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert 'prediction' in data
    assert 'probability' in data
    assert data['prediction'] in (0, 1)


def test_metrics_endpoint(client):
    r = client.get('/metrics')
    assert r.status_code == 200
    assert b'python_info' in r.content or b'#' in r.content