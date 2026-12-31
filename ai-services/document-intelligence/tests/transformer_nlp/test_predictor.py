
from types import SimpleNamespace

import pytest
import torch

from transformer_nlp.predictor import DistilBertPredictor


class MockTokenizer:

    def encode(self, text):
        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]])
        }

    def encode_batch(self, texts):
        batch_size = len(texts)

        return {
            "input_ids": torch.ones((batch_size, 3), dtype=torch.long),
            "attention_mask": torch.ones((batch_size, 3), dtype=torch.long)
        }


class MockModel(torch.nn.Module):

    def forward(self, input_ids, attention_mask):

        batch_size = input_ids.shape[0]

        logits = torch.tensor(
            [[1.0, 2.0, 3.0, 4.0, 5.0]],
            device=input_ids.device
        ).repeat(batch_size, 1)

        return SimpleNamespace(logits=logits)


@pytest.fixture
def predictor():

    instance = DistilBertPredictor(device="cpu")

    instance.model = MockModel()
    instance.tokenizer = MockTokenizer()

    instance.model.eval()

    return instance


def test_predict_returns_expected_structure(predictor):

    result = predictor.predict("Technology news article")

    assert set(result.keys()) == {
        "predicted_category",
        "confidence",
        "probabilities"
    }


def test_predict_returns_correct_category(predictor):

    result = predictor.predict("Technology news article")

    assert result["predicted_category"] == "tech"


def test_predict_returns_valid_confidence(predictor):

    result = predictor.predict("Technology news article")

    assert 0.0 <= result["confidence"] <= 1.0


def test_probabilities_sum_to_one(predictor):

    result = predictor.predict("Technology news article")

    total = sum(result["probabilities"].values())

    assert total == pytest.approx(1.0, abs=1e-6)


def test_predict_batch_returns_correct_count(predictor):

    texts = [
        "Business article",
        "Politics article",
        "Technology article"
    ]

    results = predictor.predict_batch(texts)

    assert len(results) == 3


def test_predict_batch_returns_correct_categories(predictor):

    texts = ["Article one", "Article two"]

    results = predictor.predict_batch(texts)

    assert all(
        result["predicted_category"] == "tech"
        for result in results
    )


def test_batch_probabilities_sum_to_one(predictor):

    texts = ["Article one", "Article two"]

    results = predictor.predict_batch(texts)

    for result in results:

        total = sum(result["probabilities"].values())

        assert total == pytest.approx(1.0, abs=1e-6)


def test_prediction_without_loading_raises_error():

    predictor = DistilBertPredictor(device="cpu")

    with pytest.raises(RuntimeError, match="Predictor is not loaded"):

        predictor.predict("Some news article")

# --------------------------------------------------
# Input validation tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "\n\t",
    ],
)
def test_predict_rejects_empty_text(predictor, text):

    with pytest.raises(ValueError, match="cannot be empty"):
        predictor.predict(text)


@pytest.mark.parametrize(
    "text",
    [
        None,
        123,
        12.5,
        ["Some article"],
    ],
)
def test_predict_rejects_invalid_text_type(predictor, text):

    with pytest.raises(TypeError, match="must be a string"):
        predictor.predict(text)


def test_predict_batch_rejects_empty_batch(predictor):

    with pytest.raises(ValueError, match="cannot be empty"):
        predictor.predict_batch([])


@pytest.mark.parametrize(
    "texts",
    [
        "Some article",
        None,
        123,
        ("Article one", "Article two"),
    ],
)
def test_predict_batch_rejects_invalid_batch_type(predictor, texts):

    with pytest.raises(TypeError, match="list of strings"):
        predictor.predict_batch(texts)


def test_predict_batch_rejects_batch_exceeding_limit(predictor):

    predictor.max_batch_size = 2

    texts = [
        "Article one",
        "Article two",
        "Article three",
    ]

    with pytest.raises(ValueError, match="exceeds the maximum"):
        predictor.predict_batch(texts)


def test_predict_batch_rejects_empty_text_inside_batch(predictor):

    texts = [
        "Valid article",
        "   ",
    ]

    with pytest.raises(ValueError, match="cannot be empty"):
        predictor.predict_batch(texts)


def test_predict_batch_rejects_invalid_text_type_inside_batch(predictor):

    texts = [
        "Valid article",
        None,
    ]

    with pytest.raises(TypeError, match="must be a string"):
        predictor.predict_batch(texts)

# --------------------------------------------------
# Configuration validation tests
# --------------------------------------------------

@pytest.mark.parametrize("max_length", [0, -1, 1.5, True, None])
def test_predict_rejects_invalid_max_length(max_length):

    with pytest.raises(ValueError, match="max_length"):
        DistilBertPredictor(max_length=max_length)


@pytest.mark.parametrize("max_batch_size", [0, -1, 1.5, True, None])
def test_predict_rejects_invalid_max_batch_size(max_batch_size):

    with pytest.raises(ValueError, match="max_batch_size"):
        DistilBertPredictor(max_batch_size=max_batch_size)


def test_predictor_uses_cpu_when_explicitly_configured():

    predictor = DistilBertPredictor(device="cpu")

    assert predictor.device == torch.device("cpu")


def test_predictor_rejects_invalid_device():

    with pytest.raises((RuntimeError, ValueError, TypeError)):
        DistilBertPredictor(device="invalid-device")

# --------------------------------------------------
# Model output validation tests
# --------------------------------------------------

class InvalidShapeModel(torch.nn.Module):

    def forward(self, input_ids, attention_mask):

        return SimpleNamespace(
            logits=torch.randn(input_ids.shape[0], 3)
        )


class NonFiniteModel(torch.nn.Module):

    def forward(self, input_ids, attention_mask):

        return SimpleNamespace(
            logits=torch.tensor(
                [[float("nan"), 1.0, 2.0, 3.0, 4.0]],
                device=input_ids.device,
            ).repeat(input_ids.shape[0], 1)
        )


def test_predict_rejects_unexpected_model_output_shape(predictor):

    predictor.model = InvalidShapeModel()

    with pytest.raises(RuntimeError, match="Unexpected model output shape"):
        predictor.predict("Technology news article")


def test_predict_rejects_non_finite_model_logits(predictor):

    predictor.model = NonFiniteModel()

    with pytest.raises(RuntimeError, match="non-finite logits"):
        predictor.predict("Technology news article")