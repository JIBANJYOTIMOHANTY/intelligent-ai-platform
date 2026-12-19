from torch.nn.utils.rnn import pack_padded_sequence
import torch
import torch.nn as nn

class BiLSTMClassifier(nn.Module):
    """
    Bidirectional LSTM model for text classification.
    """

    def __init__(
        self,
        vocab_size: int, 
        num_classes: int,
        embedding_dim: int = 128,
        hidden_size: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
        padding_idx: int = 0
    ) -> None:
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

        if num_classes <= 0:
            raise ValueError("num_classes must be positive")

        if embedding_dim <= 0 or hidden_size <= 0:
            raise ValueError("Model dimensions must be positive")

        if num_layers <= 0:
            raise ValueError("num_layers must be positive")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be between 0 and 1")

        if not 0 <= padding_idx < vocab_size:
            raise ValueError("padding_idx must be within vocabulary range")

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx
        )


        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            in_features=hidden_size * 2,
            out_features=num_classes
        )

        self.padding_idx = padding_idx

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        lengths = (input_ids != self.padding_idx).sum(dim=1)

        if torch.any(lengths == 0):
            raise ValueError("Input sequences cannot contain only padding tokens")
        
        embedded = self.embedding(input_ids)

        packed_embedded = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed_embedded)

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        combined_hidden = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        output = self.dropout(combined_hidden)
        logits = self.classifier(output)

        return logits