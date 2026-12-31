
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
