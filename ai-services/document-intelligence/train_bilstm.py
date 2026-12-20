
import copy
from pathlib import Path

import torch
from torch import nn

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from data.dataset_builder import BBCDatasetBuilder
from data.data_module import BBCDataModule
from models.bilstm_classifier import BiLSTMClassifier


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

NUM_EPOCHS = 20
PATIENCE = 3
BATCH_SIZE = 32
LEARNING_RATE = 0.001

MAX_LENGTH = 100
EMBEDDING_DIM = 128
HIDDEN_SIZE = 128
NUM_LAYERS = 1
DROPOUT = 0.3


# --------------------------------------------------
# 2. Prepare Dataset
# --------------------------------------------------

dataset_builder = BBCDatasetBuilder(
    max_length=MAX_LENGTH,
    random_state=42,
    min_freq=1
)

prepared_dataset = dataset_builder.build()

data_module = BBCDataModule(
    prepared_dataset=prepared_dataset,
    batch_size=BATCH_SIZE
)

vocabulary = dataset_builder.text_pipeline.vocabulary

vocab_size = len(vocabulary)
padding_idx = vocabulary.word_to_index["<PAD>"]
num_classes = len(dataset_builder.label_encoder.classes_)

print(f"Vocabulary size: {vocab_size}")
print(f"Number of classes: {num_classes}")


# --------------------------------------------------
# 3. Initialize Model
# --------------------------------------------------

model = BiLSTMClassifier(
    vocab_size=vocab_size,
    num_classes=num_classes,
    embedding_dim=EMBEDDING_DIM,
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT,
    padding_idx=padding_idx
)


# --------------------------------------------------
# 4. Select Device
# --------------------------------------------------

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

model = model.to(device)

print(f"Using device: {device}")


# --------------------------------------------------
# 5. Loss Function and Optimizer
# --------------------------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# 6. Early Stopping Variables
# --------------------------------------------------

best_val_loss = float("inf")
best_epoch = 0

epochs_without_improvement = 0

best_model_state = None


# --------------------------------------------------
# 7. Training Loop
# --------------------------------------------------

for epoch in range(NUM_EPOCHS):

    model.train()

    total_train_loss = 0.0
    total_train_samples = 0

    for inputs, labels in data_module.train_dataloader():

        inputs = inputs.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(inputs)

        # Calculate training loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        batch_size = labels.size(0)

        total_train_loss += loss.item() * batch_size
        total_train_samples += batch_size

    average_train_loss = (
        total_train_loss / total_train_samples
    )

    print(
        f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}], "
        f"Training Loss: {average_train_loss:.4f}"
    )


    # --------------------------------------------------
    # 8. Validation Loop
    # --------------------------------------------------

    model.eval()

    total_val_loss = 0.0
    total_correct = 0
    total_val_samples = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for inputs, labels in data_module.val_dataloader():

            inputs = inputs.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(inputs)

            # Calculate validation loss
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            total_val_loss += loss.item() * batch_size

            # Get predicted classes
            predictions = outputs.argmax(dim=1)

            # Count correct predictions
            total_correct += (
                predictions == labels
            ).sum().item()

            total_val_samples += batch_size

            # Store predictions and actual labels
            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )


    # --------------------------------------------------
    # 9. Calculate Validation Metrics
    # --------------------------------------------------

    average_val_loss = (
        total_val_loss / total_val_samples
    )

    val_accuracy = (
        total_correct / total_val_samples
    )

    val_precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    val_recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    val_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    print(
        f"Validation Loss: {average_val_loss:.4f}, "
        f"Accuracy: {val_accuracy:.4f}, "
        f"Precision: {val_precision:.4f}, "
        f"Recall: {val_recall:.4f}, "
        f"Macro F1: {val_f1:.4f}"
    )


    # --------------------------------------------------
    # 10. Check Validation Loss Improvement
    # --------------------------------------------------

    if average_val_loss < best_val_loss:

        best_val_loss = average_val_loss
        best_epoch = epoch + 1

        epochs_without_improvement = 0

        # Save a copy of the best model weights
        best_model_state = copy.deepcopy(
            model.state_dict()
        )

        print("Validation loss improved. Saving best model.")

    else:

        epochs_without_improvement += 1

        print(
            f"No improvement for "
            f"{epochs_without_improvement} epoch(s)."
        )


    # --------------------------------------------------
    # 11. Early Stopping
    # --------------------------------------------------

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


# --------------------------------------------------
# 12. Restore Best Model
# --------------------------------------------------

if best_model_state is None:
    raise RuntimeError("Training did not produce a valid model.")

model.load_state_dict(best_model_state)

print("\nTraining completed.")
print(f"Best epoch: {best_epoch}")
print(f"Best validation loss: {best_val_loss:.4f}")


# --------------------------------------------------
# 13. Final Validation Using Best Model
# --------------------------------------------------

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for inputs, labels in data_module.val_dataloader():

        inputs = inputs.to(device)

        # Forward pass using restored best model
        outputs = model(inputs)

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.tolist()
        )


# Calculate final metrics
val_accuracy = (
    sum(
        prediction == label
        for prediction, label in zip(
            all_predictions,
            all_labels
        )
    ) / len(all_labels)
)

val_precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

val_recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

val_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)


print("\nFinal Best Model Validation Metrics:")

print(f"Accuracy:  {val_accuracy:.4f}")
print(f"Precision: {val_precision:.4f}")
print(f"Recall:    {val_recall:.4f}")
print(f"Macro F1:  {val_f1:.4f}")


# --------------------------------------------------
# 14. Final Classification Report
# --------------------------------------------------

print("\nFinal Validation Classification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=dataset_builder.label_encoder.classes_,
        zero_division=0
    )
)


# --------------------------------------------------
# 15. Save Best Model Checkpoint
# --------------------------------------------------

checkpoint_dir = Path("artifacts/bilstm")

checkpoint_dir.mkdir(
    parents=True,
    exist_ok=True
)

checkpoint_path = (
    checkpoint_dir / "bbc_bilstm_best.pt"
)

torch.save(
    {
        "epoch": best_epoch,
        "model_state_dict": model.state_dict(),
        "validation_loss": best_val_loss,
        "validation_accuracy": val_accuracy,
        "validation_precision": val_precision,
        "validation_recall": val_recall,
        "validation_macro_f1": val_f1,
        "vocab_size": vocab_size,
        "num_classes": num_classes,
        "embedding_dim": EMBEDDING_DIM,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "padding_idx": padding_idx,
    },
    checkpoint_path
)

print(f"\nBest model saved at: {checkpoint_path}")


# --------------------------------------------------
# 16. Batch Verification
# --------------------------------------------------

model.eval()

sample_inputs, sample_labels = next(
    iter(data_module.val_dataloader())
)

sample_inputs = sample_inputs.to(device)

with torch.no_grad():

    sample_outputs = model(sample_inputs)

print("\nBatch verification:")
print(f"Input shape: {sample_inputs.shape}")
print(f"Labels shape: {sample_labels.shape}")
print(f"Output shape: {sample_outputs.shape}")
print(f"Output dtype: {sample_outputs.dtype}")
