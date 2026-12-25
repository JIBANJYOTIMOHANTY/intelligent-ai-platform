
import json
import random
from pathlib import Path

import torch

from data.dataset_loader import BBCDatasetLoader
from transformer_nlp.tokenizer import DistilBertTokenizerWrapper
from transformer_nlp.data_loader import BBCTransformerDataLoader
from transformer_nlp.model import DistilBertClassifier
from transformer_nlp.trainer import DistilBertTrainer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

RANDOM_STATE = 42
EPOCHS = 3
BATCH_SIZE = 24
PATIENCE = 2

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARTIFACT_DIR = (
    PROJECT_ROOT / "artifacts" / "transformer" / "distilbert_bbc_best"
)

HISTORY_PATH = (
    PROJECT_ROOT / "artifacts" / "transformer" / "training_history.json"
)


def set_seed(seed: int):

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():

    set_seed(RANDOM_STATE)

    # --------------------------------------------------
    # 1. Load BBC dataset
    # --------------------------------------------------

    print("\nLoading BBC dataset...")

    dataset_loader = BBCDatasetLoader()

    dataframe = dataset_loader.load_dataset()

    train_df, val_df, test_df = dataset_loader.split_dataset(
        dataframe,
        random_state=RANDOM_STATE
    )

    print(f"Training records: {len(train_df)}")
    print(f"Validation records: {len(val_df)}")
    print(f"Test records: {len(test_df)}")

    # --------------------------------------------------
    # 2. Initialize tokenizer
    # --------------------------------------------------

    print("\nInitializing tokenizer...")

    tokenizer = DistilBertTokenizerWrapper(
        model_name="distilbert-base-uncased",
        max_length=256
    )

    # --------------------------------------------------
    # 3. Create DataLoaders
    # --------------------------------------------------

    print("\nCreating DataLoaders...")

    data_loader = BBCTransformerDataLoader(
        tokenizer=tokenizer,
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    train_loader, val_loader, test_loader = (
        data_loader.create_loaders(
            train_df,
            val_df,
            test_df
        )
    )

    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")

    # --------------------------------------------------
    # 4. Load pretrained DistilBERT
    # --------------------------------------------------

    print("\nLoading DistilBERT model...")

    classifier = DistilBertClassifier()

    model = classifier.load()

    # --------------------------------------------------
    # 5. Initialize trainer
    # --------------------------------------------------

    trainer = DistilBertTrainer(
        model=model,
        learning_rate=2e-5,
        weight_decay=0.01
    )

    # --------------------------------------------------
    # 6. Training configuration
    # --------------------------------------------------

    best_macro_f1 = -1.0
    epochs_without_improvement = 0

    history = []

    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    HISTORY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------
    # 7. Training loop
    # --------------------------------------------------

    for epoch in range(EPOCHS):

        print(f"\n{'=' * 50}")
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print(f"{'=' * 50}")

        train_metrics = trainer.train_one_epoch(
            train_loader
        )

        val_metrics = trainer.evaluate(
            val_loader
        )

        print("\nTraining Metrics")
        print("----------------")
        print(f"Loss:     {train_metrics['loss']:.4f}")
        print(f"Accuracy: {train_metrics['accuracy']:.4f}")
        print(f"Macro F1: {train_metrics['macro_f1']:.4f}")

        print("\nValidation Metrics")
        print("------------------")
        print(f"Loss:     {val_metrics['loss']:.4f}")
        print(f"Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Macro F1: {val_metrics['macro_f1']:.4f}")

        history.append({
            "epoch": epoch + 1,
            "train": train_metrics,
            "validation": val_metrics
        })

        # Save training history after every epoch.
        with open(HISTORY_PATH, "w") as file:
            json.dump(history, file, indent=4)

        # --------------------------------------------------
        # 8. Save best model
        # --------------------------------------------------

        if val_metrics["macro_f1"] > best_macro_f1:

            best_macro_f1 = val_metrics["macro_f1"]

            epochs_without_improvement = 0

            trainer.model.save_pretrained(
                ARTIFACT_DIR
            )

            tokenizer.tokenizer.save_pretrained(
                ARTIFACT_DIR
            )

            print("\nBest model checkpoint saved!")

        else:

            epochs_without_improvement += 1

            print(
                "\nNo validation improvement: "
                f"{epochs_without_improvement}/{PATIENCE}"
            )

        # --------------------------------------------------
        # 9. Early stopping
        # --------------------------------------------------

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    print("\nTraining completed!")

    print(f"Best validation Macro F1: {best_macro_f1:.4f}")

    print(f"Best model location: {ARTIFACT_DIR}")

    print(f"Training history: {HISTORY_PATH}")


if __name__ == "__main__":
    main()
