
import pytest
from pydantic import ValidationError

from api.schemas.prediction import (
    PredictionRequest,
    PredictionResponse
)


def test_prediction_request_with_valid_text():

    request = PredictionRequest(
        text="Artificial intelligence is transforming technology."
    )

    assert request.text == "Artificial intelligence is transforming technology."


def test_prediction_request_trims_whitespace():

    request = PredictionRequest(
        text="   Artificial intelligence   "
    )

    assert request.text == "Artificial intelligence"


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "   ",
        "\t",
        "\n"
    ]
)
def test_prediction_request_rejects_empty_or_whitespace(text):

    with pytest.raises(ValidationError):
        PredictionRequest(text=text)


def test_prediction_response():

    response = PredictionResponse(
        predicted_category="tech"
    )

    assert response.predicted_category == "tech"


def test_prediction_request_accepts_maximum_length():
    payload = PredictionRequest(text="a" * 50_000)

    assert len(payload.text) == 50_000


def test_prediction_request_rejects_text_over_maximum_length():
    with pytest.raises(ValidationError):
        PredictionRequest(text="a" * 50_001)