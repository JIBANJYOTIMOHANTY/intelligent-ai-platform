
import pytest
from pydantic import ValidationError

from api.schemas.prediction import (
    TransformerPredictionResponse,
    TransformerBatchPredictionResponse,
    TransformerModelInfoResponse,
)


@pytest.fixture
def prediction_data():
    return {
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


def test_transformer_prediction_response_success(prediction_data):
    response = TransformerPredictionResponse(**prediction_data)

    assert response.predicted_category == "sport"
    assert response.confidence == 0.98
    assert response.probabilities["sport"] == 0.98


def test_transformer_prediction_response_missing_field():
    with pytest.raises(ValidationError):
        TransformerPredictionResponse(
            predicted_category="sport",
            confidence=0.98,
        )


def test_transformer_batch_prediction_response_success(prediction_data):
    response = TransformerBatchPredictionResponse(
        predictions=[prediction_data, prediction_data]
    )

    assert len(response.predictions) == 2
    assert response.predictions[0].predicted_category == "sport"


def test_transformer_model_info_response_success():
    response = TransformerModelInfoResponse(
        model_name="DistilBERT",
        model_type="transformer",
        device="mps",
        max_length=256,
        max_batch_size=32,
        categories=[
            "business",
            "entertainment",
            "politics",
            "sport",
            "tech",
        ],
        is_loaded=True,
    )

    assert response.model_name == "DistilBERT"
    assert response.device == "mps"
    assert response.max_length == 256
    assert response.is_loaded is True
