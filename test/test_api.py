
from fastapi.testclient import TestClient

from src.api import app


client = TestClient(app)


def test_endpoint_principal():

    response = client.get("/")

    assert response.status_code == 200


def test_documentacion():

    response = client.get("/openapi.json")

    assert response.status_code == 200
