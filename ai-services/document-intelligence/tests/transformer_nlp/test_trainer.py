import torch
import pytest

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from transformer_nlp.trainer import DistilBertTrainer


class DummyClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.classifier = nn.Linear(10, 5)

    def forward(self, input_ids, attention_mask, labels=None):

        logits = self.classifier(
            input_ids.float()
        )

        loss = None

        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)

        return type(
            "ModelOutput",
            (),
            {
                "loss": loss,
                "logits": logits
            }
        )()


@pytest.fixture
def data_loader():

    input_ids = torch.randn(32, 10)

    attention_mask = torch.ones(32, 10)

    labels = torch.randint(0, 5, (32,))

    dataset = TensorDataset(
        input_ids,
        attention_mask,
        labels
    )

    class CustomDataset(torch.utils.data.Dataset):

        def __len__(self):
            return len(dataset)

        def __getitem__(self, index):

            input_ids, attention_mask, labels = dataset[index]

            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels
            }

    return DataLoader(
        CustomDataset(),
        batch_size=8
    )


@pytest.fixture
def trainer():

    model = DummyClassifier()

    return DistilBertTrainer(model)


def test_train_one_epoch_returns_metrics(trainer, data_loader):

    metrics = trainer.train_one_epoch(data_loader)

    assert "loss" in metrics
    assert "accuracy" in metrics
    assert "macro_f1" in metrics

    assert metrics["loss"] >= 0

    assert 0 <= metrics["accuracy"] <= 1

    assert 0 <= metrics["macro_f1"] <= 1


def test_evaluate_returns_metrics(trainer, data_loader):

    metrics = trainer.evaluate(data_loader)

    assert "loss" in metrics
    assert "accuracy" in metrics
    assert "macro_f1" in metrics


def test_training_updates_model_parameters(trainer, data_loader):

    initial_parameters = [
        parameter.detach().clone()
        for parameter in trainer.model.parameters()
    ]

    trainer.train_one_epoch(data_loader)

    updated_parameters = list(trainer.model.parameters())

    assert any(
        not torch.equal(initial, updated)
        for initial, updated in zip(
            initial_parameters,
            updated_parameters
        )
    )


def test_invalid_learning_rate():

    with pytest.raises(ValueError):

        DistilBertTrainer(
            DummyClassifier(),
            learning_rate=0
        )


def test_invalid_weight_decay():

    with pytest.raises(ValueError):

        DistilBertTrainer(
            DummyClassifier(),
            weight_decay=-0.01
        )