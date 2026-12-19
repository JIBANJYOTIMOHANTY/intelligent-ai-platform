import torch

from data.dataset_builder import BBCDatasetBuilder
from data.data_module import BBCDataModule
from models.bilstm_classifier import BiLSTMClassifier

def main():
    # 1. Prepare the BBC dataset
    dataset_builder = BBCDatasetBuilder(
        max_length=100,
        random_state=42,
        min_freq=1
    )

    prepared_dataset = dataset_builder.build()

    # 2. Create DataLoaders
    data_module = BBCDataModule(
        prepared_dataset=prepared_dataset,
        batch_size=32
    )

    # 3. Get model configuration from preprocessing
    vocabulary = dataset_builder.text_pipeline.vocabulary

    vocab_size = len(vocabulary)
    padding_idx = vocabulary.word_to_index["<PAD>"]
    num_classes = len(dataset_builder.label_encoder.classes_)

    print(f"Vocabulary size: {vocab_size}")
    print(f"Number of classes: {num_classes}")

    # 4. Initialize BiLSTM model
    model = BiLSTMClassifier(
        vocab_size=vocab_size,
        num_classes=num_classes,
        embedding_dim=128,
        hidden_size=128,
        num_layers=1,
        dropout=0.3,
        padding_idx=padding_idx
    )

    # 5. Select device
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model = model.to(device)

    print(f"Using device: {device}")

    # 6. Get one batch from training DataLoader
    inputs, labels = next(iter(data_module.train_dataloader()))

    inputs = inputs.to(device)
    labels = labels.to(device)

    # 7. Forward pass
    outputs = model(inputs)

    print("\nBatch verification:")
    print(f"Input shape: {inputs.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Output shape: {outputs.shape}")
    print(f"Output dtype: {outputs.dtype}")


if __name__ == "__main__":
    main()

