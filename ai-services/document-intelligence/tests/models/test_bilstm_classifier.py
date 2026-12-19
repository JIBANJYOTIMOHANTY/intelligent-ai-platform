
import pytest
import torch
import torch.nn as nn

from models.bilstm_classifier import BiLSTMClassifier


@pytest.fixture
def model():
    return BiLSTMClassifier(
        vocab_size=1000,
        num_classes=5,
        embedding_dim=64,
        hidden_size=32,
        padding_idx=0,
    )


def test_forward_output_shape(model):
    input_ids = torch.randint(2, 1000, (32, 100))

    output = model(input_ids)

    assert output.shape == (32, 5)


def test_forward_output_dtype(model):
    input_ids = torch.randint(2, 1000, (8, 100))

    output = model(input_ids)

    assert output.dtype == torch.float32


def test_gradient_flow(model):
    model.train()

    input_ids = torch.randint(2, 1000, (8, 100))
    labels = torch.randint(0, 5, (8,))

    criterion = nn.CrossEntropyLoss()

    output = model(input_ids)
    loss = criterion(output, labels)

    loss.backward()

    assert model.embedding.weight.grad is not None
    assert model.lstm.weight_ih_l0.grad is not None
    assert model.classifier.weight.grad is not None

    assert model.embedding.weight.grad.abs().sum() > 0


def test_padding_is_ignored(model):
    model.eval()

    sequence_with_padding = torch.tensor([[12, 25, 37, 0, 0]])
    sequence_with_less_padding = torch.tensor([[12, 25, 37, 0]])

    with torch.no_grad():
        output1 = model(sequence_with_padding)
        output2 = model(sequence_with_less_padding)

    assert torch.allclose(output1, output2, atol=1e-6)


def test_all_padding_sequence_raises_error(model):
    input_ids = torch.zeros((1, 100), dtype=torch.long)

    with pytest.raises(ValueError, match="only padding"):
        model(input_ids)
