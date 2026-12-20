
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

from data.dataset_builder import BBCDatasetBuilder
from data.data_module import BBCDataModule
from models.bilstm_classifier import BiLSTMClassifier


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------
MAX_LENGTH = 100
BATCH_SIZE = 32

CHECKPOINT_PATH = Path(
    "artifacts/bilstm/bbc_bilstm_best.pt"
)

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
class_names = dataset_builder.label_encoder.classes_

print(f"Vocabulary size: {len(vocabulary)}")
print(f"Classes: {class_names}")

# --------------------------------------------------
# 3. Select Device
# --------------------------------------------------
device = torch.device(
    'mps' if torch.backends.mps.is_available() else 'cpu'
)

print(f"Using device: {device}")

# --------------------------------------------------
# 4. Load Best Model Checkpoint
# --------------------------------------------------
if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

# --------------------------------------------------
# 5. Initialize Model
# --------------------------------------------------
model = BiLSTMClassifier(
    vocab_size=checkpoint['vocab_size'],
    num_classes=checkpoint['num_classes'],
    embedding_dim=checkpoint['embedding_dim'],
    hidden_size=checkpoint['hidden_size'],
    num_layers=checkpoint['num_layers'],
    dropout=checkpoint['dropout'],
    padding_idx=checkpoint['padding_idx']
)

model.load_state_dict(checkpoint['model_state_dict'])

model = model.to(device)
model.eval()

print(f"Loaded checkpoint from epoch: {checkpoint['epoch']}")
print(
    f"Checkpoint validation loss: "
    f"{checkpoint['validation_loss']:.4f}"
)

# --------------------------------------------------
# 6. Generate Predictions
# --------------------------------------------------
all_predictions = []
all_labels = []

with torch.no_grad():
    for inputs, labels in data_module.test_dataloader():
        inputs = inputs.to(device)
        outputs = model(inputs)
        predictions = outputs.argmax(dim=1)
        all_predictions.extend(
            predictions.cpu().tolist()
        )
        all_labels.extend(
            labels.tolist()
        )

# --------------------------------------------------
# 7. Calculate Evaluation Metrics
# --------------------------------------------------
accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print("\nTest Accuracy:")
print(f"{accuracy:.4f}")

# --------------------------------------------------
# 8. Generate Confusion Matrix
# --------------------------------------------------
num_classes = len(class_names)
cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(num_classes))
)

print("\nConfusion Matrix:")
print(cm)

# --------------------------------------------------
# 9. Classification Report
# --------------------------------------------------
print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=0
    )
)

# --------------------------------------------------
# 10. Visualize Confusion Matrix
# --------------------------------------------------
plt.figure(figsize=(10,7))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("BiLSTM Test Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

# --------------------------------------------------
# 11. Save Confusion Matrix
# --------------------------------------------------
output_dir = Path("artifacts/bilstm")

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

output_path = (
    output_dir / "confusion_matrix_test.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"\nConfusion matrix saved at: {output_path}")

plt.show()