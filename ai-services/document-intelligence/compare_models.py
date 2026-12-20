
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from data.dataset_loader import BBCDatasetLoader
from data.dataset_builder import BBCDatasetBuilder
from models.bilstm_classifier import BiLSTMClassifier

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

RANDOM_STATE = 42
MAX_LENGTH = 100
BATCH_SIZE = 32

PROJECT_ROOT = Path(__file__).resolve().parent

TRADITIONAL_MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "traditional_ml"
    / "bbc_news_classifier.joblib"
)

BILSTM_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "bilstm"
    / "bbc_bilstm_best.pt"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "model_comparison"


# --------------------------------------------------
# 2. Load the same test dataset
# --------------------------------------------------

print("=" * 65)
print("PREPARING TEST DATA")
print("=" * 65)

loader = BBCDatasetLoader()
dataset = loader.load_dataset()

train_df, val_df, test_df = loader.split_dataset(
    dataset,
    random_state=RANDOM_STATE
)

X_test_text = test_df["text"].tolist()
y_test_labels = test_df["category"].tolist()

print(f"Training samples: {len(train_df)}")
print(f"Validation samples: {len(val_df)}")
print(f"Testing samples: {len(test_df)}")


# --------------------------------------------------
# 3. Load LinearSVC artifact
# --------------------------------------------------

print("\nLoading LinearSVC model...")

if not TRADITIONAL_MODEL_PATH.exists():
    raise FileNotFoundError(TRADITIONAL_MODEL_PATH)

traditional_artifacts = joblib.load(TRADITIONAL_MODEL_PATH)

svm_model = traditional_artifacts["model"]
feature_extractor = traditional_artifacts["feature_extractor"]
svm_label_encoder = traditional_artifacts["label_encoder"]
metadata = traditional_artifacts["metadata"]

svm_classes = list(svm_label_encoder.classes_)

print("Model type:", metadata["model_type"])
print("Training samples:", metadata["training_samples"])
print("TF-IDF features:", metadata["feature_count"])
print("Classes:", svm_classes)

# --------------------------------------------------
# 4. Load BiLSTM dataset and checkpoint
# --------------------------------------------------

print("\nPreparing BiLSTM dataset...")

dataset_builder = BBCDatasetBuilder(
    max_length=MAX_LENGTH,
    random_state=RANDOM_STATE,
    min_freq=1
)

prepared_dataset = dataset_builder.build()

vocabulary = dataset_builder.text_pipeline.vocabulary
bilstm_classes = list(dataset_builder.label_encoder.classes_)

if svm_classes != bilstm_classes:
    raise ValueError(
        "Category ordering differs between the two models."
    )

if len(X_test_text) != len(prepared_dataset.X_test):
    raise ValueError("Test dataset sizes do not match.")

print("Vocabulary size:", len(vocabulary))
print("BiLSTM classes:", bilstm_classes)


# --------------------------------------------------
# 5. Verify identical test labels
# --------------------------------------------------

y_true_svm = np.asarray(
    svm_label_encoder.transform(y_test_labels)
)

y_true_bilstm = np.asarray(prepared_dataset.y_test)

if not np.array_equal(y_true_svm, y_true_bilstm):
    raise ValueError(
        "The test labels do not match. "
        "Check preprocessing and dataset splitting."
    )

print("\nTest-set verification successful.")
print("Both models will be evaluated on the same articles.")


# --------------------------------------------------
# 6. Select device
# --------------------------------------------------

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("\nUsing device:", device)


# --------------------------------------------------
# 7. Load BiLSTM checkpoint
# --------------------------------------------------

print("\nLoading BiLSTM checkpoint...")

if not BILSTM_CHECKPOINT_PATH.exists():
    raise FileNotFoundError(BILSTM_CHECKPOINT_PATH)

checkpoint = torch.load(
    BILSTM_CHECKPOINT_PATH,
    map_location=device
)

bilstm_model = BiLSTMClassifier(
    vocab_size=checkpoint["vocab_size"],
    num_classes=checkpoint["num_classes"],
    embedding_dim=checkpoint["embedding_dim"],
    hidden_size=checkpoint["hidden_size"],
    num_layers=checkpoint["num_layers"],
    dropout=checkpoint["dropout"],
    padding_idx=checkpoint["padding_idx"]
)

bilstm_model.load_state_dict(
    checkpoint["model_state_dict"]
)

bilstm_model = bilstm_model.to(device)
bilstm_model.eval()

print("Loaded checkpoint epoch:", checkpoint["epoch"])
print(
    "Checkpoint validation loss:",
    f"{checkpoint['validation_loss']:.4f}"
)


# --------------------------------------------------
# 8. LinearSVC predictions
# --------------------------------------------------

print("\nGenerating LinearSVC predictions...")

start_time = perf_counter()

X_test_tfidf = feature_extractor.transform(X_test_text)
svm_predictions = svm_model.predict(X_test_tfidf)

svm_time = perf_counter() - start_time

svm_predictions = np.asarray(svm_predictions)


# --------------------------------------------------
# 9. BiLSTM predictions
# --------------------------------------------------

print("Generating BiLSTM predictions...")

X_test_sequences = torch.tensor(
    prepared_dataset.X_test,
    dtype=torch.long
)

bilstm_predictions = []

def synchronize_device():
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


synchronize_device()
start_time = perf_counter()

with torch.no_grad():

    for start in range(0, len(X_test_sequences), BATCH_SIZE):

        end = start + BATCH_SIZE

        inputs = X_test_sequences[start:end].to(device)

        outputs = bilstm_model(inputs)

        predictions = outputs.argmax(dim=1)

        bilstm_predictions.extend(
            predictions.cpu().tolist()
        )

synchronize_device()
bilstm_time = perf_counter() - start_time

bilstm_predictions = np.asarray(bilstm_predictions)


# --------------------------------------------------
# 10. Calculate evaluation metrics
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_weighted": f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        )
    }


svm_metrics = calculate_metrics(
    y_true_svm,
    svm_predictions
)

bilstm_metrics = calculate_metrics(
    y_true_bilstm,
    bilstm_predictions
)


# --------------------------------------------------
# 11. Display comparison
# --------------------------------------------------

print("\n" + "=" * 75)
print("MODEL COMPARISON RESULTS")
print("=" * 75)

print(
    f"{'Metric':<22}"
    f"{'LinearSVC':>18}"
    f"{'BiLSTM':>18}"
)

print("-" * 60)

for metric in svm_metrics:

    print(
        f"{metric:<22}"
        f"{svm_metrics[metric]:>18.4f}"
        f"{bilstm_metrics[metric]:>18.4f}"
    )

print("-" * 60)

print(f"{'Inference time (sec)':<22}{svm_time:>18.4f}{bilstm_time:>18.4f}")

print(f"\nTest samples: {len(y_true_svm)}")
print(
    f"LinearSVC training samples: "
    f"{metadata['training_samples']}"
)
print("BiLSTM training samples: 1557")


# --------------------------------------------------
# 12. Classification reports
# --------------------------------------------------

print("\n" + "=" * 65)
print("LINEARSVC CLASSIFICATION REPORT")
print("=" * 65)

print(
    classification_report(
        y_true_svm,
        svm_predictions,
        labels=list(range(len(svm_classes))),
        target_names=svm_classes,
        zero_division=0
    )
)

print("\n" + "=" * 65)
print("BILSTM CLASSIFICATION REPORT")
print("=" * 65)

print(
    classification_report(
        y_true_bilstm,
        bilstm_predictions,
        labels=list(range(len(bilstm_classes))),
        target_names=bilstm_classes,
        zero_division=0
    )
)


# --------------------------------------------------
# 13. Generate confusion matrices
# --------------------------------------------------

svm_cm = confusion_matrix(
    y_true_svm,
    svm_predictions,
    labels=list(range(len(svm_classes)))
)

bilstm_cm = confusion_matrix(
    y_true_bilstm,
    bilstm_predictions,
    labels=list(range(len(bilstm_classes)))
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 6),
    constrained_layout=True
)

for ax, cm, title in [
    (axes[0], svm_cm, "LinearSVC"),
    (axes[1], bilstm_cm, "BiLSTM")
]:

    image = ax.imshow(cm, cmap="Blues")

    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks(range(len(svm_classes)))
    ax.set_yticks(range(len(svm_classes)))

    ax.set_xticklabels(svm_classes, rotation=45)
    ax.set_yticklabels(svm_classes)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

fig.colorbar(image, ax=axes, shrink=0.8)


confusion_matrix_path = (
    OUTPUT_DIR / "model_comparison_confusion_matrix.png"
)

plt.savefig(
    confusion_matrix_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nConfusion matrices saved to:")
print(confusion_matrix_path)

print("\nModel comparison completed successfully.")
