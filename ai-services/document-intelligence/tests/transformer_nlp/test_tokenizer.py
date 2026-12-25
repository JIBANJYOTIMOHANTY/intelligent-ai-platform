
import pytest
import torch

from transformer_nlp.tokenizer import DistilBertTokenizerWrapper


@pytest.fixture(scope="module")
def tokenizer():
    return DistilBertTokenizerWrapper(max_length=32)


def test_encode_returns_correct_shapes(tokenizer):
    result = tokenizer.encode("Apple announced a new smartphone.")

    assert result["input_ids"].shape == (1, 32)
    assert result["attention_mask"].shape == (1, 32)


def test_encode_returns_tensors(tokenizer):
    result = tokenizer.encode("Technology is evolving.")

    assert isinstance(result["input_ids"], torch.Tensor)
    assert isinstance(result["attention_mask"], torch.Tensor)


def test_encode_attention_mask(tokenizer):
    result = tokenizer.encode("Apple announced a new smartphone.")

    assert result["attention_mask"].sum().item() > 0
    assert result["attention_mask"].sum().item() < 32


def test_encode_rejects_empty_text(tokenizer):
    with pytest.raises(ValueError):
        tokenizer.encode("")


def test_encode_rejects_non_string(tokenizer):
    with pytest.raises(TypeError):
        tokenizer.encode(123)


def test_encode_batch_returns_correct_shapes(tokenizer):
    texts = [
        "Apple announced a new smartphone.",
        "Government introduced economic policies.",
        "Manchester United won the match."
    ]

    result = tokenizer.encode_batch(texts)

    assert result["input_ids"].shape == (3, 32)
    assert result["attention_mask"].shape == (3, 32)


def test_encode_batch_rejects_empty_batch(tokenizer):
    with pytest.raises(ValueError):
        tokenizer.encode_batch([])


def test_encode_batch_rejects_invalid_text(tokenizer):
    texts = ["Valid sentence.", "", "Another sentence."]

    with pytest.raises(ValueError):
        tokenizer.encode_batch(texts)
