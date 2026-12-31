
from unittest.mock import MagicMock, patch

import pytest

from api.core.exceptions import InvalidDocumentError, ModelNotReadyError
from api.services.transformer_prediction_service import (
    TransformerPredictionService,
)


@pytest.fixture
def service():
    return TransformerPredictionService()


def test_service_initial_state(service):
    assert service.predictor is None
    assert service.is_loaded is False


def test_predict_before_loading_raises_error(service):
    with pytest.raises(ModelNotReadyError):
        service.predict("Sample document")


def test_predict_batch_before_loading_raises_error(service):
    with pytest.raises(ModelNotReadyError):
        service.predict_batch(["Sample document"])


def test_model_info_before_loading_raises_error(service):
    with pytest.raises(ModelNotReadyError):
        service.get_model_info()


@patch(
    "api.services.transformer_prediction_service.DistilBertPredictor"
)
def test_load_model_success(mock_predictor_class, service):
    mock_predictor = MagicMock()
    mock_predictor_class.return_value = mock_predictor

    result = service.load_model()

    mock_predictor_class.assert_called_once()
    mock_predictor.load.assert_called_once()

    assert result is service
    assert service.predictor is mock_predictor
    assert service.is_loaded is True


def test_predict_success(service):
    service.predictor = MagicMock()
    service.is_loaded = True

    expected = {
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
    service.predictor.predict.return_value = expected

    result = service.predict("A football match report")

    assert result == expected
    service.predictor.predict.assert_called_once_with(
        "A football match report"
    )


def test_predict_invalid_input(service):
    service.predictor = MagicMock()
    service.is_loaded = True
    service.predictor.predict.side_effect = ValueError(
        "Text must not be empty."
    )

    with pytest.raises(InvalidDocumentError):
        service.predict("")


def test_predict_batch_success(service):
    service.predictor = MagicMock()
    service.is_loaded = True

    expected = [
        {
            "predicted_category": "sport",
            "confidence": 0.98,
            "probabilities": {},
        },
        {
            "predicted_category": "business",
            "confidence": 0.95,
            "probabilities": {},
        },
    ]
    service.predictor.predict_batch.return_value = expected

    result = service.predict_batch(["Football news", "Market news"])

    assert result == expected
    service.predictor.predict_batch.assert_called_once_with(
        ["Football news", "Market news"]
    )


def test_predict_batch_invalid_input(service):
    service.predictor = MagicMock()
    service.is_loaded = True
    service.predictor.predict_batch.side_effect = ValueError(
        "Batch must not be empty."
    )

    with pytest.raises(InvalidDocumentError):
        service.predict_batch([])


def test_get_model_info_success(service):
    service.predictor = MagicMock()
    service.is_loaded = True
    service.predictor.device = "mps"
    service.predictor.max_length = 256
    service.predictor.max_batch_size = 32
    service.predictor.model.config.id2label = {
        0: "business",
        1: "entertainment",
        2: "politics",
        3: "sport",
        4: "tech",
    }

    result = service.get_model_info()

    assert result["model_name"] == "DistilBERT"
    assert result["model_type"] == "transformer"
    assert result["device"] == "mps"
    assert result["max_length"] == 256
    assert result["max_batch_size"] == 32
    assert result["categories"] == [
        "business",
        "entertainment",
        "politics",
        "sport",
        "tech",
    ]
    assert result["is_loaded"] is True
