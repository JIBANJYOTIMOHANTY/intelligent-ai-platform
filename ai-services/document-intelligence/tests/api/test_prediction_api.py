import pytest

from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    """
    Create a test client and manage application lifespan.
    """

    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "message": "Document Intelligence API is running",
        "status": "healthy"
    }


@pytest.mark.parametrize(
    "text, expected_category",
    [
        (
            "The football team won the championship after scoring three goals.",
            "sport"
        ),
        (
            "Artificial intelligence and machine learning are transforming software development.",
            "tech"
        ),
        (
            "The company reported increased revenue and profits following strong market performance.",
            "business"
        )
    ]
)
def test_predict_endpoint(client, text, expected_category):

    response = client.post(
        "/api/v1/predict",
        json={"text": text}
    )

    assert response.status_code == 200

    assert response.json()["predicted_category"] == expected_category


def test_predict_endpoint_with_empty_text(client):

    response = client.post(
        "/api/v1/predict",
        json={"text": ""}
    )

    assert response.status_code == 422


def test_predict_endpoint_with_whitespace(client):

    response = client.post(
        "/api/v1/predict",
        json={"text": "   "}
    )

    assert response.status_code == 422


def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "healthy"
    }


def test_readiness_endpoint(client):

    response = client.get("/ready")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ready",
        "model_loaded": True
    }
