from pydantic import ValidationError
import pytest

from fastapi.testclient import TestClient
from unittest.mock import patch
from api.main import app
from api.core.exceptions import ModelNotReadyError
from api.services.prediction_service import PredictionService
from api.schemas.prediction import PredictionRequest, PredictionResponse, BatchPredictionRequest

from unittest.mock import MagicMock, patch
from api.services.transformer_prediction_service import (
    TransformerPredictionService,
)

@pytest.fixture(scope="module")
def client():
    """
    Create a test client with a mocked transformer model.
    The traditional ML model loads normally.
    """

    def mock_transformer_load(service):
        predictor = MagicMock()

        predictor.device = "cpu"
        predictor.max_length = 256
        predictor.max_batch_size = 32

        predictor.model.config.id2label = {
            0: "business",
            1: "entertainment",
            2: "politics",
            3: "sport",
            4: "tech",
        }

        prediction = {
            "predicted_category": "sport",
            "confidence": 0.98,
            "probabilities": {
                "business": 0.001,
                "entertainment": 0.002,
                "politics": 0.003,
                "sport": 0.98,
                "tech": 0.014,
            },
        }

        predictor.predict.return_value = prediction
        predictor.predict_batch.return_value = [
            prediction,
            {
                "predicted_category": "business",
                "confidence": 0.95,
                "probabilities": {
                    "business": 0.95,
                    "entertainment": 0.01,
                    "politics": 0.01,
                    "sport": 0.02,
                    "tech": 0.01,
                },
            },
        ]

        service.predictor = predictor
        service.is_loaded = True

        return service

    with patch.object(
        TransformerPredictionService,
        "load_model",
        mock_transformer_load,
    ):
        with TestClient(
            app,
            raise_server_exceptions=False,
        ) as test_client:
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


def test_prediction_service_unexpected_error(client):

    service = app.state.prediction_service

    with patch.object(
        service,
        "predict",
        side_effect=Exception("Simulated internal failure")
    ):
        response = client.post(
            "/api/v1/predict",
            json={
                "text": "Artificial intelligence is transforming technology."
            }
        )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Internal server error."
    }

def test_prediction_service_not_loaded(client):

    service = app.state.prediction_service
    original_state = service.is_loaded

    try:
        service.is_loaded = False

        response = client.post(
            "/api/v1/predict",
            json={
                "text": "Artificial intelligence is transforming technology."
            }
        )

    finally:
        service.is_loaded = original_state

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Prediction model is not available."
    }


def test_batch_prediction_success(client):
    payload = {
        "texts": [
            "The football team won the championship.",
            "The company reported increased profits.",
            "The government announced a new policy."
        ]
    }

    response = client.post(
        "/api/v1/predict/batch",
        json=payload
    )

    assert response.status_code == 200

    data = response.json()

    assert "predictions" in data
    assert len(data["predictions"]) == 3

    for prediction in data["predictions"]:
        assert prediction["predicted_category"] in [
            "business",
            "entertainment",
            "politics",
            "sport",
            "tech"
        ]


def test_batch_prediction_empty_list(client):
    response = client.post(
        "/api/v1/predict/batch",
        json={"texts": []}
    )

    assert response.status_code == 422


def test_batch_prediction_more_than_20_documents(client):
    response = client.post(
        "/api/v1/predict/batch",
        json={"texts": ["Sample document"] * 21}
    )

    assert response.status_code == 422


def test_batch_prediction_whitespace_document(client):
    response = client.post(
        "/api/v1/predict/batch",
        json={"texts": ["Valid document", "   "]}
    )

    assert response.status_code == 422

def test_batch_prediction_document_exceeds_maximum_length(client):
    response = client.post(
        "/api/v1/predict/batch",
        json={"texts": ["a" * 50_001]}
    )

    assert response.status_code == 422


def test_model_info_success(client):
    response = client.get("/api/v1/model/info")

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == "LinearSVC"
    assert data["model_type"] == "linear_svm"
    assert data["feature_extractor"] == "TfidfFeatureExtractor"

    assert data["categories"] == [
        "business",
        "entertainment",
        "politics",
        "sport",
        "tech"
    ]

    assert data["is_loaded"] is True


def test_model_info_model_not_loaded(client):
    service = app.state.prediction_service
    original_status = service.is_loaded

    try:
        service.is_loaded = False

        response = client.get("/api/v1/model/info")

        assert response.status_code == 503
        assert response.json()["detail"] == "Prediction model is not available."

    finally:
        service.is_loaded = original_status

@pytest.fixture
def prediction_service():
    """
    Create and load the trained prediction service.
    """
    service = PredictionService()
    service.load_model()
    return service


def test_predict_with_scores_model_not_loaded():
    """
    Verify that prediction fails when the model is not loaded.
    """

    service = PredictionService()

    with pytest.raises(ModelNotReadyError, match="Prediction model is not available."):
        
        service.predict_with_scores(
            "The football team won the championship."
        )


def test_predict_with_scores_empty_text(prediction_service):
    """
    Verify that empty text raises ValueError.
    """

    with pytest.raises(
        ValueError,
        match="Document text cannot be empty."
    ):
        prediction_service.predict_with_scores("")


def test_predict_with_scores_whitespace_text(prediction_service):
    """
    Verify that whitespace-only text raises ValueError.
    """

    with pytest.raises(
        ValueError,
        match="Document text cannot be empty."
    ):
        prediction_service.predict_with_scores("   ")

def test_predict_details_success(client):
    """
    Verify detailed prediction returns category and decision scores.
    """

    response = client.post(
        "/api/v1/predict/details",
        json={
            "text": (
                "The football team won the championship "
                "after an exciting final."
            )
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["predicted_category"] == "sport"

    assert set(data["decision_scores"].keys()) == {
        "business",
        "entertainment",
        "politics",
        "sport",
        "tech"
    }

    assert len(data["decision_scores"]) == 5

    assert data["decision_scores"]["sport"] == max(
        data["decision_scores"].values()
    )


def test_predict_details_empty_text(client):
    """
    Verify empty document validation.
    """

    response = client.post(
        "/api/v1/predict/details",
        json={"text": "   "}
    )

    assert response.status_code == 422


def test_predict_details_model_not_loaded(client):
    """
    Verify response when prediction model is unavailable.
    """

    service = app.state.prediction_service
    original_status = service.is_loaded

    try:
        service.is_loaded = False

        response = client.post(
            "/api/v1/predict/details",
            json={"text": "A football championship final."}
        )

        assert response.status_code == 503
        assert response.json()["detail"] == "Prediction model is not available."

    finally:
        service.is_loaded = original_status


def test_batch_prediction_request_with_valid_texts():
    request = BatchPredictionRequest(
        texts=[
            "Artificial intelligence is growing.",
            "Machine learning is useful."
        ]
    )

    assert len(request.texts) == 2


def test_batch_prediction_request_trims_whitespace():
    request = BatchPredictionRequest(
        texts=["  First document  ", "  Second document  "]
    )

    assert request.texts == [
        "First document",
        "Second document"
    ]


def test_batch_prediction_request_rejects_empty_list():
    with pytest.raises(ValidationError):
        BatchPredictionRequest(texts=[])


def test_batch_prediction_request_rejects_more_than_20_documents():
    with pytest.raises(ValidationError):
        BatchPredictionRequest(texts=["Document"] * 21)


def test_batch_prediction_request_accepts_maximum_documents():
    request = BatchPredictionRequest(
        texts=["Document"] * 20
    )

    assert len(request.texts) == 20


def test_batch_prediction_request_rejects_whitespace_document():
    with pytest.raises(ValidationError):
        BatchPredictionRequest(
            texts=["Valid document", "   "]
        )


def test_batch_prediction_request_accepts_maximum_document_length():
    request = BatchPredictionRequest(
        texts=["a" * 50_000]
    )

    assert len(request.texts[0]) == 50_000


def test_batch_prediction_request_rejects_oversized_document():
    with pytest.raises(ValidationError):
        BatchPredictionRequest(
            texts=["a" * 50_001]
        )

def test_predict_endpoint_rejects_oversized_request(client):
    """
    Verify that the HTTP middleware rejects requests
    exceeding the configured 2 MiB limit.
    """

    oversized_body = (
        b'{"text":"'
        + b"a" * (2 * 1024 * 1024)
        + b'"}'
    )

    response = client.post(
        "/api/v1/predict",
        content=oversized_body,
        headers={
            "Content-Type": "application/json"
        }
    )

    assert response.status_code == 413

    assert response.json() == {
        "detail": "Request body exceeds the maximum allowed size."
    }

def test_transformer_predict_endpoint(client):
    response = client.post(
        "/api/v1/transformer/predict",
        json={
            "text": "The football team won the championship."
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["predicted_category"] == "sport"
    assert data["confidence"] == 0.98
    assert data["probabilities"]["sport"] == 0.98
    assert len(data["probabilities"]) == 5


def test_transformer_predict_endpoint_with_empty_text(client):
    response = client.post(
        "/api/v1/transformer/predict",
        json={"text": ""},
    )

    assert response.status_code == 422


def test_transformer_batch_prediction_success(client):
    response = client.post(
        "/api/v1/transformer/predict/batch",
        json={
            "texts": [
                "The football team won the championship.",
                "The company reported increased profits.",
            ]
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["predictions"]) == 2
    assert data["predictions"][0]["predicted_category"] == "sport"
    assert data["predictions"][1]["predicted_category"] == "business"


def test_transformer_batch_prediction_empty_list(client):
    response = client.post(
        "/api/v1/transformer/predict/batch",
        json={"texts": []},
    )

    assert response.status_code == 422


def test_transformer_model_info_endpoint(client):
    response = client.get(
        "/api/v1/transformer/model/info"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == "DistilBERT"
    assert data["model_type"] == "transformer"
    assert data["device"] == "cpu"
    assert data["max_length"] == 256
    assert data["max_batch_size"] == 32
    assert data["is_loaded"] is True


def test_transformer_readiness_endpoint(client):
    response = client.get("/ready/transformer")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ready",
        "transformer_model_loaded": True,
    }
