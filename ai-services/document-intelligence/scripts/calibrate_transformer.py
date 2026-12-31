
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import pandas as pd

from torch.utils.data import DataLoader

from transformers import AutoModelForSequenceClassification

from sklearn.metrics import accuracy_score

from data.dataset_loader import BBCDatasetLoader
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

OUTPUT_PATH = OUTPUT_DIR / "calibration_results.json"

RANDOM_STATE = 42
BATCH_SIZE = 24
MAX_LENGTH = 256
NUM_BINS = 10


# --------------------------------------------------
# Expected Calibration Error
# --------------------------------------------------

def calculate_ece(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    num_bins: int = 10
) -> float:

    confidences, predictions = torch.max(
        probabilities,
        dim=1
    )

    accuracies = predictions.eq(labels)

    bin_boundaries = torch.linspace(
        0,
        1,
        num_bins + 1,
        device=probabilities.device
    )

    ece = torch.zeros(
        1,
        device=probabilities.device
    )

    for bin_index in range(num_bins):

        lower = bin_boundaries[bin_index]
        upper = bin_boundaries[bin_index + 1]

        if bin_index == 0:
            in_bin = (
                (confidences >= lower)
                & (confidences <= upper)
            )
        else:
            in_bin = (
                (confidences > lower)
                & (confidences <= upper)
            )

        if in_bin.any():

            bin_accuracy = accuracies[in_bin].float().mean()

            bin_confidence = confidences[in_bin].mean()

            bin_fraction = in_bin.float().mean()

            ece += (
                torch.abs(bin_accuracy - bin_confidence)
                * bin_fraction
            )

    return ece.item()


# --------------------------------------------------
# Temperature Scaling
# --------------------------------------------------

def find_optimal_temperature(
    logits: torch.Tensor,
    labels: torch.Tensor
) -> float:

    temperature = torch.nn.Parameter(
        torch.ones(1, device=logits.device)
    )

    optimizer = torch.optim.LBFGS(
        [temperature],
        lr=0.01,
        max_iter=100
    )

    def closure():

        optimizer.zero_grad()

        # Temperature must always remain positive.
        safe_temperature = temperature.clamp(min=0.05, max=10.0)

        loss = F.cross_entropy(
            logits / safe_temperature,
            labels
        )

        loss.backward()

        return loss

    optimizer.step(closure)

    return temperature.detach().clamp(
        min=0.05,
        max=10.0
    ).item()


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("Starting DistilBERT calibration...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Model directory not found: {MODEL_DIR}"
        )

    # --------------------------------------------------
    # 1. Select device
    # --------------------------------------------------

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Calibration device: {device}")

    # --------------------------------------------------
    # 2. Load dataset and reproduce original split
    # --------------------------------------------------

    print("\nLoading BBC dataset...")

    dataset_loader = BBCDatasetLoader()

    dataframe = dataset_loader.load_dataset()

    train_df, val_df, test_df = dataset_loader.split_dataset(
        dataframe,
        random_state=RANDOM_STATE
    )

    print(f"Training records:   {len(train_df)}")
    print(f"Validation records: {len(val_df)}")
    print(f"Test records:       {len(test_df)}")

    # --------------------------------------------------
    # 3. Load tokenizer
    # --------------------------------------------------

    print("\nLoading saved tokenizer...")

    tokenizer = DistilBertTokenizerWrapper(
        model_name=str(MODEL_DIR),
        max_length=MAX_LENGTH
    )

    # --------------------------------------------------
    # 4. Create validation DataLoader
    # --------------------------------------------------

    data_loader = BBCTransformerDataLoader(
        tokenizer=tokenizer,
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    _, val_loader, _ = data_loader.create_loaders(
        train_df,
        val_df,
        test_df
    )

    # --------------------------------------------------
    # 5. Load trained model
    # --------------------------------------------------

    print("\nLoading fine-tuned DistilBERT...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR
    )

    model.to(device)
    model.eval()

    # --------------------------------------------------
    # 6. Collect validation logits and labels
    # --------------------------------------------------

    all_logits = []
    all_labels = []

    print("\nGenerating validation predictions...")

    with torch.inference_mode():

        for batch in val_loader:

            input_ids = batch["input_ids"].to(device)

            attention_mask = batch["attention_mask"].to(device)

            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            all_logits.append(
                outputs.logits
            )

            all_labels.append(
                labels
            )

    logits = torch.cat(all_logits, dim=0)

    labels = torch.cat(all_labels, dim=0)

    assert len(logits) == len(val_df)
    assert len(labels) == len(val_df)

    # --------------------------------------------------
    # 7. Calculate metrics before calibration
    # --------------------------------------------------

    probabilities_before = torch.softmax(
        logits,
        dim=1
    )

    predictions_before = torch.argmax(
        logits,
        dim=1
    )

    accuracy_before = accuracy_score(
        labels.cpu().numpy(),
        predictions_before.cpu().numpy()
    )

    ece_before = calculate_ece(
        probabilities_before,
        labels,
        NUM_BINS
    )

    nll_before = F.cross_entropy(
        logits,
        labels
    ).item()

    confidence_before = probabilities_before.max(
        dim=1
    ).values.mean().item()

    # --------------------------------------------------
    # 8. Learn optimal temperature
    # --------------------------------------------------

    print("\nFinding optimal temperature...")

    optimal_temperature = find_optimal_temperature(
        logits,
        labels
    )

    # --------------------------------------------------
    # 9. Calculate metrics after calibration
    # --------------------------------------------------

    calibrated_logits = logits / optimal_temperature

    probabilities_after = torch.softmax(
        calibrated_logits,
        dim=1
    )

    predictions_after = torch.argmax(
        calibrated_logits,
        dim=1
    )

    accuracy_after = accuracy_score(
        labels.cpu().numpy(),
        predictions_after.cpu().numpy()
    )

    ece_after = calculate_ece(
        probabilities_after,
        labels,
        NUM_BINS
    )

    nll_after = F.cross_entropy(
        calibrated_logits,
        labels
    ).item()

    confidence_after = probabilities_after.max(
        dim=1
    ).values.mean().item()

    # --------------------------------------------------
    # 10. Print results
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("DISTILBERT CALIBRATION RESULTS")
    print("=" * 65)

    print(f"Validation samples: {len(labels)}")
    print(f"Optimal temperature: {optimal_temperature:.4f}")

    print("\nBEFORE CALIBRATION")
    print("-" * 65)

    print(f"Accuracy:            {accuracy_before:.4f}")
    print(f"Average confidence:  {confidence_before:.4f}")
    print(f"Expected Calibration Error: {ece_before:.4f}")
    print(f"Negative Log-Likelihood:    {nll_before:.4f}")

    print("\nAFTER CALIBRATION")
    print("-" * 65)

    print(f"Accuracy:            {accuracy_after:.4f}")
    print(f"Average confidence:  {confidence_after:.4f}")
    print(f"Expected Calibration Error: {ece_after:.4f}")
    print(f"Negative Log-Likelihood:    {nll_after:.4f}")

    print("\nCALIBRATION IMPROVEMENT")
    print("-" * 65)

    print(
        f"ECE reduction: {(ece_before - ece_after):.4f}"
    )

    print(
        f"NLL reduction: {(nll_before - nll_after):.4f}"
    )

    # --------------------------------------------------
    # 11. Save calibration results
    # --------------------------------------------------

    results = {
        "model": "distilbert-base-uncased",
        "calibration_method": "temperature_scaling",
        "calibration_dataset": "validation",
        "validation_samples": len(labels),
        "temperature": optimal_temperature,
        "num_bins": NUM_BINS,
        "before_calibration": {
            "accuracy": accuracy_before,
            "average_confidence": confidence_before,
            "ece": ece_before,
            "negative_log_likelihood": nll_before
        },
        "after_calibration": {
            "accuracy": accuracy_after,
            "average_confidence": confidence_after,
            "ece": ece_after,
            "negative_log_likelihood": nll_after
        }
    }

    with open(OUTPUT_PATH, "w") as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nCalibration completed!")

    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
