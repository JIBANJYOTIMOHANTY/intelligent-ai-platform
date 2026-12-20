
from pathlib import Path
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
    confusion_matrix,
)

from data.dataset_loader import BBCDatasetLoader
from data.label_encoder import CategoryLabelEncoder
from traditional_ml.tfidf_vectorizer import TfidfFeatureExtractor
from traditional_ml.model_trainer import TraditionalMLTrainer
from data.dataset_builder import BBCDatasetBuilder
from models.bilstm_classifier import BiLSTMClassifier


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

RANDOM_STATE = 42
BATCH_SIZE = 32

PROJECT_ROOT = Path(__file__).resolve().parent

BILSTM_CHECKPOINT_PATH = (
    PROJECT_ROOT / "artifacts" / "bilstm" / "bbc_bilstm_best.pt"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "model_comparison_equal_data"


# ---------------------------------------------------------
# 1. PREPARE SHARED DATA
# ---------------------------------------------------------

print("=" * 65)
print("PREPARING SHARED DATA")
print("=" * 65)

loader = BBCDatasetLoader()

dataset = loader.load_dataset()

train_df, val_df, test_df = loader.split_dataset(
    dataset,
    random_state=RANDOM_STATE,
)

X_train_text = train_df["text"].tolist()
y_train_text = train_df["category"].tolist()

X_test_text = test_df["text"].tolist()
y_test_text = test_df["category"].tolist()

print(f"Training samples: {len(X_train_text)}")
print(f"Validation samples: {len(val_df)}")
print(f"Testing samples: {len(X_test_text)}")


# ---------------------------------------------------------
# 2. TRAIN LINEARSVC USING TRAINING DATA ONLY
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("TRAINING LINEARSVC ON 1,557 SAMPLES")
print("=" * 65)

label_encoder = CategoryLabelEncoder()

y_train_encoded = label_encoder.fit_transform(y_train_text)
y_test_encoded = label_encoder.transform(y_test_text)

feature_extractor = TfidfFeatureExtractor(
    ngram_range=(1, 2),
    min_df=3,
)

X_train_tfidf = feature_extractor.fit_transform(X_train_text)
X_test_tfidf = feature_extractor.transform(X_test_text)

svm_trainer = TraditionalMLTrainer(
    model_type="linear_svm",
    random_state=RANDOM_STATE,
    max_iter=5000,
    C=2.0,
)

svm_trainer.fit(X_train_tfidf, y_train_encoded)

print("LinearSVC training completed.")
print(f"Training samples: {len(X_train_text)}")
print(f"TF-IDF features: {X_train_tfidf.shape[1]}")


# ---------------------------------------------------------
# 3. PREPARE BILSTM DATASET
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("PREPARING BILSTM DATASET")
print("=" * 65)

dataset_builder = BBCDatasetBuilder(
    max_length=100,
    random_state=RANDOM_STATE,
    min_freq=1,
)

prepared_dataset = dataset_builder.build()

# Verify that both models use identical test labels.
if not np.array_equal(
    y_test_encoded,
    prepared_dataset.y_test,
):
    raise ValueError(
        "Test labels do not match between LinearSVC and BiLSTM."
    )

print("Shared test-set verification successful.")


# ---------------------------------------------------------
# 4. LOAD BILSTM CHECKPOINT
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("LOADING BILSTM CHECKPOINT")
print("=" * 65)

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

print(f"Using device: {device}")

checkpoint = torch.load(
    BILSTM_CHECKPOINT_PATH,
    map_location=device,
)

bilstm_model = BiLSTMClassifier(
    vocab_size=checkpoint["vocab_size"],
    num_classes=checkpoint["num_classes"],
    embedding_dim=checkpoint["embedding_dim"],
    hidden_size=checkpoint["hidden_size"],
    num_layers=checkpoint["num_layers"],
    dropout=checkpoint["dropout"],
    padding_idx=checkpoint["padding_idx"],
)

bilstm_model.load_state_dict(checkpoint["model_state_dict"])
bilstm_model.to(device)
bilstm_model.eval()

print(f"Loaded checkpoint epoch: {checkpoint['epoch']}")


# ---------------------------------------------------------
# 5. LINEARSVC PREDICTIONS
# ---------------------------------------------------------

print("\nGenerating LinearSVC predictions...")

start_time = time.perf_counter()

svm_predictions = svm_trainer.predict(X_test_tfidf)

svm_inference_time = time.perf_counter() - start_time


# ---------------------------------------------------------
# 6. BILSTM PREDICTIONS
# ---------------------------------------------------------

print("Generating BiLSTM predictions...")

X_test_sequences = prepared_dataset.X_test

bilstm_predictions = []

start_time = time.perf_counter()

with torch.no_grad():
    for start in range(0, len(X_test_sequences), BATCH_SIZE):

        batch = X_test_sequences[start:start + BATCH_SIZE]

        batch_tensor = torch.as_tensor(
            batch,
            dtype=torch.long,
            device=device,
        )

        outputs = bilstm_model(batch_tensor)

        predictions = torch.argmax(outputs, dim=1)

        bilstm_predictions.extend(
            predictions.cpu().numpy().tolist()
        )

bilstm_inference_time = time.perf_counter() - start_time

bilstm_predictions = np.array(bilstm_predictions)


# ---------------------------------------------------------
# 7. EVALUATE BOTH MODELS
# ---------------------------------------------------------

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
        ),
    }


svm_metrics = calculate_metrics(
    y_test_encoded,
    svm_predictions,
)

bilstm_metrics = calculate_metrics(
    prepared_dataset.y_test,
    bilstm_predictions,
)


# ---------------------------------------------------------
# 8. PRINT COMPARISON
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("CONTROLLED MODEL COMPARISON")
print("=" * 75)

print(f"{'Metric':<25} {'LinearSVC':>15} {'BiLSTM':>15}")
print("-" * 60)

for metric in svm_metrics:

    print(
        f"{metric:<25}"
        f"{svm_metrics[metric]:>15.4f}"
        f"{bilstm_metrics[metric]:>15.4f}"
    )

print("-" * 60)

print(
    f"{'Inference time (sec)':<25}"
    f"{svm_inference_time:>15.4f}"
    f"{bilstm_inference_time:>15.4f}"
)

print("\nTraining samples:")
print(f"LinearSVC: {len(X_train_text)}")
print("BiLSTM:    1557 (existing checkpoint training set)")

print(f"\nTest samples: {len(X_test_text)}")


# ---------------------------------------------------------
# 9. CLASSIFICATION REPORTS
# ---------------------------------------------------------

class_names = label_encoder.classes_

print("\n" + "=" * 65)
print("LINEARSVC CLASSIFICATION REPORT")
print("=" * 65)

print(
    classification_report(
        y_test_encoded,
        svm_predictions,
        target_names=class_names,
        zero_division=0,
    )
)

print("\n" + "=" * 65)
print("BILSTM CLASSIFICATION REPORT")
print("=" * 65)

print(
    classification_report(
        prepared_dataset.y_test,
        bilstm_predictions,
        target_names=class_names,
        zero_division=0,
    )
)


# ---------------------------------------------------------
# 10. SAVE CONFUSION MATRICES
# ---------------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(16, 6),
    constrained_layout=True,
)

ConfusionMatrixDisplay(
    confusion_matrix(y_test_encoded, svm_predictions),
    display_labels=class_names,
).plot(
    ax=axes[0],
    cmap="Blues",
    colorbar=False,
)

axes[0].set_title("LinearSVC - Equal Training Data")

ConfusionMatrixDisplay(
    confusion_matrix(
        prepared_dataset.y_test,
        bilstm_predictions,
    ),
    display_labels=class_names,
).plot(
    ax=axes[1],
    cmap="Blues",
    colorbar=False,
)

axes[1].set_title("BiLSTM - Equal Training Data")

output_path = OUTPUT_DIR / "equal_data_confusion_matrix.png"

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

print("\nConfusion matrices saved to:")
print(output_path)

print("\nControlled model comparison completed successfully.")
