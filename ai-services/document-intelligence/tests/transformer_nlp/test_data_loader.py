
import pandas as pd
import torch
import pytest

from transformer_nlp.tokenizer import DistilBertTokenizerWrapper
from transformer_nlp.data_loader import BBCTransformerDataLoader
from transformer_nlp.dataset import BBCTransformerDataset


@pytest.fixture
def dataframes():
    train_df = pd.DataFrame({
        "text": ["Apple released a smartphone."] * 30,
        "category": ["tech"] * 30
    })

    val_df = pd.DataFrame({
        "text": ["Government introduced policies."] * 10,
        "category": ["politics"] * 10
    })

    test_df = pd.DataFrame({
        "text": ["Football team won the match."] * 10,
        "category": ["sport"] * 10
    })

    return train_df, val_df, test_df


def test_create_loaders(dataframes):
    tokenizer = DistilBertTokenizerWrapper(max_length=32)

    loader_builder = BBCTransformerDataLoader(
        tokenizer=tokenizer,
        batch_size=8
    )

    train_loader, val_loader, test_loader = (
        loader_builder.create_loaders(*dataframes)
    )

    assert isinstance(train_loader.dataset, BBCTransformerDataset)
    assert isinstance(val_loader.dataset, BBCTransformerDataset)
    assert isinstance(test_loader.dataset, BBCTransformerDataset)

    assert len(train_loader.dataset) == 30
    assert len(val_loader.dataset) == 10
    assert len(test_loader.dataset) == 10

    assert train_loader.batch_size == 8
    assert val_loader.batch_size == 8
    assert test_loader.batch_size == 8


def test_batch_structure(dataframes):
    tokenizer = DistilBertTokenizerWrapper(max_length=32)

    loader_builder = BBCTransformerDataLoader(
        tokenizer=tokenizer,
        batch_size=8
    )

    train_loader, _, _ = loader_builder.create_loaders(*dataframes)

    batch = next(iter(train_loader))

    assert batch["input_ids"].shape == (8, 32)
    assert batch["attention_mask"].shape == (8, 32)
    assert batch["labels"].shape == (8,)

    assert batch["labels"].dtype == torch.long


def test_invalid_batch_size():
    tokenizer = DistilBertTokenizerWrapper(max_length=32)

    with pytest.raises(ValueError):
        BBCTransformerDataLoader(tokenizer, batch_size=0)


def test_invalid_num_workers():
    tokenizer = DistilBertTokenizerWrapper(max_length=32)

    with pytest.raises(ValueError):
        BBCTransformerDataLoader(tokenizer, num_workers=-1)
