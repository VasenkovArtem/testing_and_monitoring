from fastapi.testclient import TestClient
from ml_service.app import app

client = TestClient(app)


def test_service_runs():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"