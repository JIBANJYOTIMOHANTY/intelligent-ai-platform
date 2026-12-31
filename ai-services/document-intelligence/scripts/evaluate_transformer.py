import json
from pathlib import Path

import torch
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from transformers import AutoModelForSequenceClassification

from data.dataset_loader import BBCDatasetLoader
from transformer_nlp.labels import ID2LABEL
from transformer_nlp.tokenizer import DistilBertTokenizerWrapper
from transformer_nlp.data_loader import BBCTransformerDataLoader


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "transformer"
    / "distilbert_bbc_best"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "transformer"

RANDOM_STATE = 42
BATCH_SIZE = 24
MAX_LENGTH = 256


def main():

    # --------------------------------------------------
    # 1. Select device
    # --------------------------------------------------

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Evaluation device: {device}")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Validate model directory
    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Saved model directory not found: {MODEL_DIR}"
        )

    # --------------------------------------------------
    # 2. Load BBC dataset and reproduce original split
    # --------------------------------------------------

    print("\nLoading BBC dataset...")

    dataset_loader = BBCDatasetLoader()
    dataframe = dataset_loader.load_dataset()

    train_df, val_df, test_df = dataset_loader.split_dataset(
        dataframe,
        random_state=RANDOM_STATE
    )

    print(f"Test records: {len(test_df)}")

    # --------------------------------------------------
    # 3. Load saved tokenizer
    # --------------------------------------------------

    print("\nLoading saved tokenizer...")

    tokenizer = DistilBertTokenizerWrapper(
        model_name=str(MODEL_DIR),
        max_length=MAX_LENGTH
    )

    # --------------------------------------------------
    # 4. Create test DataLoader
    # --------------------------------------------------

    print("\nCreating test DataLoader...")

    data_loader = BBCTransformerDataLoader(
        tokenizer=tokenizer,
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    _, _, test_loader = data_loader.create_loaders(
        train_df,
        val_df,
        test_df
    )

    # --------------------------------------------------
    # 5. Load best fine-tuned DistilBERT model
    # --------------------------------------------------

    print("\nLoading best fine-tuned DistilBERT model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR
    )

    model.to(device)
    model.eval()

    # --------------------------------------------------
    # 6. Evaluate on test data
    # --------------------------------------------------

    total_loss = 0.0

    actual_labels = []
    predicted_labels = []
    predicted_confidences = []

    print("\nEvaluating test dataset...")

    with torch.inference_mode():

        for batch in test_loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            # Accumulate batch loss
            total_loss += outputs.loss.item() * labels.size(0)

            # Predicted class
            predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

            # Prediction probabilities
            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )

            # Highest probability for each prediction
            confidence = torch.max(
                probabilities,
                dim=1
            ).values

            # Collect results
            actual_labels.extend(
                labels.cpu().tolist()
            )

            predicted_labels.extend(
                predictions.cpu().tolist()
            )

            predicted_confidences.extend(
                confidence.cpu().tolist()
            )

    # --------------------------------------------------
    # 7. Validate prediction counts
    # --------------------------------------------------

    assert len(actual_labels) == len(test_df), (
        "Actual label count does not match test dataset size."
    )

    assert len(predicted_labels) == len(test_df), (
        "Prediction count does not match test dataset size."
    )

    assert len(predicted_confidences) == len(test_df), (
        "Confidence count does not match test dataset size."
    )

    # --------------------------------------------------
    # 8. Save individual test predictions
    # --------------------------------------------------

    prediction_df = test_df[
        ["text", "category"]
    ].reset_index(drop=True).copy()

    prediction_df["predicted_category"] = [
        ID2LABEL[int(label)]
        for label in predicted_labels
    ]

    prediction_df["confidence"] = predicted_confidences

    prediction_df["is_correct"] = (
        prediction_df["category"]
        == prediction_df["predicted_category"]
    )

    prediction_path = OUTPUT_DIR / "test_predictions.csv"

    prediction_df.to_csv(
        prediction_path,
        index=False
    )

    print(
        f"\nIndividual predictions saved to: {prediction_path}"
    )

    # --------------------------------------------------
    # 9. Calculate evaluation metrics
    # --------------------------------------------------

    test_loss = total_loss / len(test_df)

    accuracy = accuracy_score(
        actual_labels,
        predicted_labels
    )

    macro_f1 = f1_score(
        actual_labels,
        predicted_labels,
        average="macro"
    )

    labels = list(range(len(ID2LABEL)))

    target_names = [
        ID2LABEL[label_id]
        for label_id in labels
    ]

    report = classification_report(
        actual_labels,
        predicted_labels,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=labels
    )

    # --------------------------------------------------
    # 10. Print evaluation results
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("DISTILBERT TEST RESULTS")
    print("=" * 55)

    print(f"Test Loss:     {test_loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Macro F1:      {macro_f1:.4f}")

    print("\nPer-category Classification Report")
    print("-----------------------------------")

    print(
        classification_report(
            actual_labels,
            predicted_labels,
            labels=labels,
            target_names=target_names,
            zero_division=0
        )
    )

    print("\nConfusion Matrix")
    print("----------------")

    print(
        pd.DataFrame(
            matrix,
            index=target_names,
            columns=target_names
        )
    )

    # --------------------------------------------------
    # 11. Save evaluation results
    # --------------------------------------------------

    results = {
        "model": "distilbert-base-uncased",
        "test_samples": len(test_df),
        "test_loss": test_loss,
        "test_accuracy": accuracy,
        "test_macro_f1": macro_f1,
        "classification_report": report
    }

    with open(
        OUTPUT_DIR / "test_evaluation.json",
        "w"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # Save confusion matrix
    pd.DataFrame(
        matrix,
        index=target_names,
        columns=target_names
    ).to_csv(
        OUTPUT_DIR / "confusion_matrix.csv"
    )

    # --------------------------------------------------
    # 12. Completion
    # --------------------------------------------------

    print("\nEvaluation completed!")

    print(f"Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()