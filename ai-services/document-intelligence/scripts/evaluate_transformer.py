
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


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    PROJECT_ROOT / "artifacts" / "transformer" / "distilbert_bbc_best"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "transformer"

RANDOM_STATE = 42
BATCH_SIZE = 24

def main():

    # 1. Select device
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Evaluation device: {device}")

    # 2. Load BBC dataset and reproduce the original split
    print("\nLoading BBC dataset...")    

    dataset_loader = BBCDatasetLoader()
    dataframe = dataset_loader.load_dataset()

    train_df, val_df, test_df = dataset_loader.split_dataset(dataframe, random_state=RANDOM_STATE)

    print(f"Test records: {len(test_df)}")


    # 3. Load tokenizer from saved checkpoint
    print("\nLoading saved tokenizer...")
    tokenizer = DistilBertTokenizerWrapper(model_name=str(MODEL_DIR), max_length=256)

    # 4. Create test DataLoader
    data_loader = BBCTransformerDataLoader(tokenizer, BATCH_SIZE, num_workers=0)
    _, _, test_loader = data_loader.create_loaders(train_df, val_df, test_df)

    # 5. Load best fine-tuned model
    print("\nLoading best fine-tuned DistilBERT model...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(device)
    model.eval()

    # 6. Evaluate on test data
    total_loss = 0.0
    actual_labels = []
    predicted_labels = []

    print("\nEvaluating test dataset...")
    with torch.inference_mode():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

            total_loss += outputs.loss.item() * labels.size(0)

            predictions = torch.argmax(outputs.logits, dim=1)
            actual_labels.extend(labels.cpu().tolist())
            predicted_labels.extend(predictions.cpu().tolist())

        # 7. Calculate metrics
        test_loss = total_loss / len(test_df)

        accuracy = accuracy_score(actual_labels, predicted_labels)
        macro_f1 = f1_score(actual_labels, predicted_labels, average='macro')

        labels = list(range(len(ID2LABEL)))

        target_names = [
            ID2LABEL[label_id]
            for label_id in labels
        ]

        report = classification_report(actual_labels, predicted_labels, labels=labels, target_names=target_names, output_dict=True, zero_division=0)
        matrix = confusion_matrix(actual_labels, predicted_labels, labels=labels)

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

        # 9. Save evaluation results
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

        pd.DataFrame(
            matrix,
            index=target_names,
            columns=target_names
        ).to_csv(
            OUTPUT_DIR / "confusion_matrix.csv"
        )

        print("\nEvaluation completed!")

        print(
            f"Results saved in: {OUTPUT_DIR}"
        )

if __name__=="__main__":
    main()