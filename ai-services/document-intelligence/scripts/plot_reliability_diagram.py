import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

from data.dataset_loader import BBCDatasetLoader
from transformer_nlp.tokenizer import DistilBertTokenizerWrapper
from transformer_nlp.data_loader import BBCTransformerDataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "transformer"
    / "distilbert_bbc_best"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "transformer"

PLOT_PATH = OUTPUT_DIR / "reliability_diagram.png"
CSV_PATH = OUTPUT_DIR / "reliability_bins.csv"
METRICS_PATH = OUTPUT_DIR / "reliability_metrics.json"

BATCH_SIZE = 24
MAX_LENGTH = 256
NUM_BINS = 10

# Optimal temperature obtained from calibration_results.json.
TEMPERATURE = 0.9979


def calculate_reliability_data(
    probabilities: np.ndarray,
    labels: np.ndarray,
    num_bins: int = 10,
):
    """
    Calculate confidence and accuracy for each confidence bin.
    """

    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct_predictions = (predictions == labels).astype(float)

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)

    bin_results = []
    ece = 0.0

    total_samples = len(labels)

    for bin_index in range(num_bins):

        lower = bin_edges[bin_index]
        upper = bin_edges[bin_index + 1]

        if bin_index == num_bins - 1:
            mask = (
                (confidences >= lower)
                & (confidences <= upper)
            )
        else:
            mask = (
                (confidences >= lower)
                & (confidences < upper)
            )

        sample_count = int(mask.sum())

        if sample_count == 0:
            continue

        average_confidence = float(confidences[mask].mean())
        accuracy = float(correct_predictions[mask].mean())

        confidence_gap = abs(average_confidence - accuracy)

        ece += (
            sample_count / total_samples
        ) * confidence_gap

        bin_results.append({
            "bin_lower": float(lower),
            "bin_upper": float(upper),
            "sample_count": sample_count,
            "average_confidence": average_confidence,
            "accuracy": accuracy,
            "confidence_gap": confidence_gap,
        })

    return bin_results, float(ece)


def main():

    print("Starting reliability diagram generation...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Model directory not found: {MODEL_DIR}"
        )

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Evaluation device: {device}")

    # --------------------------------------------------
    # 1. Load BBC dataset and reproduce the same split
    # --------------------------------------------------

    print("\nLoading BBC dataset...")

    dataset_loader = BBCDatasetLoader()

    dataframe = dataset_loader.load_dataset()

    train_df, val_df, test_df = dataset_loader.split_dataset(
        dataframe,
        random_state=42,
    )

    print(f"Validation records: {len(val_df)}")

    # --------------------------------------------------
    # 2. Load tokenizer and validation dataloader
    # --------------------------------------------------

    print("\nLoading saved tokenizer...")

    tokenizer = DistilBertTokenizerWrapper(
        model_name=str(MODEL_DIR),
        max_length=MAX_LENGTH,
    )

    data_loader = BBCTransformerDataLoader(
        tokenizer=tokenizer,
        batch_size=BATCH_SIZE,
        num_workers=0,
    )

    _, val_loader, _ = data_loader.create_loaders(
        train_df,
        val_df,
        test_df,
    )

    # --------------------------------------------------
    # 3. Load trained model
    # --------------------------------------------------

    print("\nLoading fine-tuned DistilBERT...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR
    )

    model.to(device)
    model.eval()

    # --------------------------------------------------
    # 4. Generate validation logits
    # --------------------------------------------------

    print("\nGenerating validation predictions...")

    all_logits = []
    all_labels = []

    with torch.inference_mode():

        for batch in val_loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            all_logits.append(outputs.logits.cpu())
            all_labels.append(labels.cpu())

    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)

    if len(logits) != len(val_df):
        raise ValueError("Validation prediction count mismatch.")

    # --------------------------------------------------
    # 5. Calculate original and calibrated probabilities
    # --------------------------------------------------

    print("\nCalculating confidence scores...")

    probabilities_before = torch.softmax(
        logits,
        dim=1,
    ).numpy()

    calibrated_logits = logits / TEMPERATURE

    probabilities_after = torch.softmax(
        calibrated_logits,
        dim=1,
    ).numpy()

    labels_array = labels.numpy()

    # --------------------------------------------------
    # 6. Calculate reliability bins
    # --------------------------------------------------

    before_bins, ece_before = calculate_reliability_data(
        probabilities_before,
        labels_array,
        NUM_BINS,
    )

    after_bins, ece_after = calculate_reliability_data(
        probabilities_after,
        labels_array,
        NUM_BINS,
    )

    # --------------------------------------------------
    # 7. Plot reliability diagram
    # --------------------------------------------------

    print("\nGenerating reliability diagram...")

    plt.figure(figsize=(9, 7))

    # Perfect calibration reference
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    # Original model
    plt.plot(
        [item["average_confidence"] for item in before_bins],
        [item["accuracy"] for item in before_bins],
        marker="o",
        linewidth=2,
        label=f"Before calibration (ECE={ece_before:.4f})",
    )

    # Temperature-scaled model
    plt.plot(
        [item["average_confidence"] for item in after_bins],
        [item["accuracy"] for item in after_bins],
        marker="s",
        linewidth=2,
        label=f"After calibration (ECE={ece_after:.4f})",
    )

    plt.xlabel("Average predicted confidence")
    plt.ylabel("Actual accuracy")

    plt.title(
        "DistilBERT Reliability Diagram\n"
        "BBC News Validation Dataset"
    )

    plt.xlim(0, 1)
    plt.ylim(0, 1)

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PLOT_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close()

    # --------------------------------------------------
    # 8. Save bin-level results
    # --------------------------------------------------

    import pandas as pd

    rows = []

    for calibration_type, bins in [
        ("before", before_bins),
        ("after", after_bins),
    ]:

        for item in bins:

            rows.append({
                "calibration_type": calibration_type,
                **item,
            })

    pd.DataFrame(rows).to_csv(
        CSV_PATH,
        index=False,
    )

    # --------------------------------------------------
    # 9. Save summary metrics
    # --------------------------------------------------

    results = {
        "model": "DistilBERT",
        "dataset": "BBC News",
        "split": "validation",
        "validation_samples": len(labels_array),
        "temperature": TEMPERATURE,
        "number_of_bins": NUM_BINS,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "reliability_bins_before": before_bins,
        "reliability_bins_after": after_bins,
    }

    with open(METRICS_PATH, "w") as file:
        json.dump(
            results,
            file,
            indent=4,
        )

    # --------------------------------------------------
    # 10. Print results
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("DISTILBERT RELIABILITY ANALYSIS")
    print("=" * 65)

    print(f"Validation samples: {len(labels_array)}")
    print(f"Temperature:        {TEMPERATURE}")
    print(f"Number of bins:     {NUM_BINS}")

    print("\nExpected Calibration Error")
    print("-" * 65)

    print(f"Before calibration: {ece_before:.6f}")
    print(f"After calibration:  {ece_after:.6f}")

    print("\nGenerated files:")
    print(f"Reliability diagram: {PLOT_PATH}")
    print(f"Bin results CSV:     {CSV_PATH}")
    print(f"Metrics JSON:        {METRICS_PATH}")

    print("\nReliability analysis completed!")


if __name__ == "__main__":
    main()