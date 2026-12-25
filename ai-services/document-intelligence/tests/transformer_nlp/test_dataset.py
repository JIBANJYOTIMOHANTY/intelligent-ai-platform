
import pytest
import pandas as pd
import torch

from transformer_nlp.dataset import BBCTransformerDataset
from transformer_nlp.tokenizer import DistilBertTokenizerWrapper


@pytest.fixture(scope="module")
def tokenizer():
    return DistilBertTokenizerWrapper(max_length=32)


@pytest.fixture
def dataframe():
    return pd.DataFrame({
        "text": [
            "Apple announced a new smartphone.",
            "Government introduced economic policies.",
            "Manchester United won the football match.",
            "New movie released this weekend.",
            "Stock markets reported strong growth."
        ],
        "category": [
            "tech",
            "politics",
            "sport",
            "entertainment",
            "business"
        ]
    })


@pytest.fixture
def dataset(dataframe, tokenizer):
    return BBCTransformerDataset(dataframe, tokenizer)


def test_dataset_length(dataset):
    assert len(dataset) == 5


def test_dataset_item_contains_required_keys(dataset):
    sample = dataset[0]

    assert "input_ids" in sample
    assert "attention_mask" in sample
    assert "labels" in sample


def test_dataset_tensor_shapes(dataset):
    sample = dataset[0]

    assert sample["input_ids"].shape == (32,)
    assert sample["attention_mask"].shape == (32,)
    assert sample["labels"].shape == torch.Size([])


def test_dataset_tensor_types(dataset):
    sample = dataset[0]

    assert sample["input_ids"].dtype == torch.long
    assert sample["attention_mask"].dtype == torch.long
    assert sample["labels"].dtype == torch.long


def test_label_mapping(dataset):
    expected_labels = torch.tensor(
        [4, 2, 3, 1, 0],
        dtype=torch.long
    )

    assert torch.equal(dataset.labels, expected_labels)


def test_empty_dataframe_raises_error(tokenizer):
    dataframe = pd.DataFrame(columns=["text", "category"])

    with pytest.raises(ValueError):
        BBCTransformerDataset(dataframe, tokenizer)


def test_missing_column_raises_error(tokenizer):
    dataframe = pd.DataFrame({
        "text": ["Sample article."]
    })

    with pytest.raises(ValueError):
        BBCTransformerDataset(dataframe, tokenizer)


def test_missing_values_raise_error(tokenizer):
    dataframe = pd.DataFrame({
        "text": ["Sample article."],
        "category": [None]
    })

    with pytest.raises(ValueError):
        BBCTransformerDataset(dataframe, tokenizer)


def test_unknown_category_raises_error(tokenizer):
    dataframe = pd.DataFrame({
        "text": ["Sample article."],
        "category": ["technology"]
    })

    with pytest.raises(ValueError):
        BBCTransformerDataset(dataframe, tokenizer)


def test_empty_text_raises_error(tokenizer):
    dataframe = pd.DataFrame({
        "text": [""],
        "category": ["tech"]
    })

    with pytest.raises(ValueError):
        BBCTransformerDataset(dataframe, tokenizer)
