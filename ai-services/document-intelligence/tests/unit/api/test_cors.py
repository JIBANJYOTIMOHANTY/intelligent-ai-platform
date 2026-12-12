
from fastapi.testclient import TestClient

from api.main import app


def test_cors_allows_angular_origin():
    client = TestClient(app)

    response = client.options(
        "/api/v1/predict",
        headers={
            "Origin": "http://localhost:4200",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type"
        }
    )

    assert response.status_code == 200

    assert (
        response.headers["access-control-allow-origin"]
        == "http://localhost:4200"
    )

    assert response.headers["access-control-allow-credentials"] == "true"


def test_cors_rejects_unauthorized_origin():
    client = TestClient(app)

    response = client.options(
        "/api/v1/predict",
        headers={
            "Origin": "http://malicious-site.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type"
        }
    )

    assert response.status_code == 400

    assert "access-control-allow-origin" not in response.headers

def test_cors_headers_present_on_error_response():
    client = TestClient(app, raise_server_exceptions=False)

    response = client.get(
        "/api/v1/predict",
        headers={
            "Origin": "http://localhost:4200"
        }
    )

    assert response.status_code in (405, 422)

    assert (
        response.headers["access-control-allow-origin"]
        == "http://localhost:4200"
    )
