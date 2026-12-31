import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRANSFORMER_DIR = (
    PROJECT_ROOT / "artifacts" / "transformer"
)

OUTPUT_DIR = TRANSFORMER_DIR

DISTILBERT_RESULTS_PATH = (
    TRANSFORMER_DIR / "test_evaluation.json"
)

EXPECTED_TRAIN_SAMPLES = 1557
EXPECTED_TEST_SAMPLES = 334


# --------------------------------------------------
# Historical baseline results
# Same train/test split: 1557 / 334
# --------------------------------------------------

BASELINE_RESULTS = [
    {
        "model": "LinearSVC (TF-IDF)",
        "train_samples": EXPECTED_TRAIN_SAMPLES,
        "test_samples": EXPECTED_TEST_SAMPLES,
        "accuracy": 0.9671,
        "macro_f1": 0.9658,
        "weighted_f1": 0.9671
    },
    {
        "model": "BiLSTM",
        "train_samples": EXPECTED_TRAIN_SAMPLES,
        "test_samples": EXPECTED_TEST_SAMPLES,
        "accuracy": 0.8084,
        "macro_f1": 0.8066,
        "weighted_f1": 0.8095
    }
]


def load_distilbert_results():

    if not DISTILBERT_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"DistilBERT evaluation results not found: "
            f"{DISTILBERT_RESULTS_PATH}"
        )

    with open(DISTILBERT_RESULTS_PATH, "r") as file:
        results = json.load(file)

    classification_report = results["classification_report"]

    weighted_f1 = classification_report["weighted avg"]["f1-score"]

    return {
        "model": "DistilBERT",
        "train_samples": EXPECTED_TRAIN_SAMPLES,
        "test_samples": results["test_samples"],
        "accuracy": results["test_accuracy"],
        "macro_f1": results["test_macro_f1"],
        "weighted_f1": weighted_f1
    }


def validate_results(results):

    for result in results:

        if result["train_samples"] != EXPECTED_TRAIN_SAMPLES:
            raise ValueError(
                f"Unexpected training sample count for {result['model']}"
            )

        if result["test_samples"] != EXPECTED_TEST_SAMPLES:
            raise ValueError(
                f"Unexpected test sample count for {result['model']}"
            )


def generate_comparison():

    # --------------------------------------------------
    # 1. Load model results
    # --------------------------------------------------

    print("Loading model evaluation results...")

    distilbert_results = load_distilbert_results()

    results = BASELINE_RESULTS + [distilbert_results]

    # --------------------------------------------------
    # 2. Validate experimental consistency
    # --------------------------------------------------

    validate_results(results)

    # --------------------------------------------------
    # 3. Create comparison DataFrame
    # --------------------------------------------------

    comparison_df = pd.DataFrame(results)

    # Rank models using macro F1
    comparison_df["macro_f1_rank"] = (
        comparison_df["macro_f1"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    comparison_df = comparison_df.sort_values(
        by="macro_f1",
        ascending=False
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 4. Calculate DistilBERT improvements
    # --------------------------------------------------

    distilbert = comparison_df[
        comparison_df["model"] == "DistilBERT"
    ].iloc[0]

    improvement_rows = []

    for _, row in comparison_df.iterrows():

        if row["model"] == "DistilBERT":
            continue

        improvement_rows.append({
            "baseline_model": row["model"],
            "accuracy_improvement_pp": round(
                (distilbert["accuracy"] - row["accuracy"]) * 100,
                2
            ),
            "macro_f1_improvement_pp": round(
                (distilbert["macro_f1"] - row["macro_f1"]) * 100,
                2
            )
        })

    improvement_df = pd.DataFrame(improvement_rows)

    # --------------------------------------------------
    # 5. Display comparison results
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("BBC NEWS CLASSIFICATION - MODEL COMPARISON")
    print("=" * 75)

    print(
        f"Training samples: {EXPECTED_TRAIN_SAMPLES}"
    )

    print(
        f"Testing samples:  {EXPECTED_TEST_SAMPLES}"
    )

    print("\nMODEL PERFORMANCE")
    print("-" * 75)

    display_df = comparison_df[
        [
            "model",
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "macro_f1_rank"
        ]
    ].copy()

    for column in ["accuracy", "macro_f1", "weighted_f1"]:
        display_df[column] = (
            display_df[column] * 100
        ).map(lambda value: f"{value:.2f}%")

    print(display_df.to_string(index=False))

    print("\nDISTILBERT IMPROVEMENT")
    print("-" * 75)

    print(
        improvement_df.to_string(index=False)
    )

    # --------------------------------------------------
    # 6. Save comparison CSV
    # --------------------------------------------------

    comparison_csv = OUTPUT_DIR / "model_comparison.csv"

    comparison_df.to_csv(
        comparison_csv,
        index=False
    )

    # --------------------------------------------------
    # 7. Save improvement CSV
    # --------------------------------------------------

    improvement_csv = OUTPUT_DIR / "model_improvements.csv"

    improvement_df.to_csv(
        improvement_csv,
        index=False
    )

    # --------------------------------------------------
    # 8. Save JSON report
    # --------------------------------------------------

    comparison_json = OUTPUT_DIR / "model_comparison.json"

    report = {
        "dataset": "BBC News Classification",
        "training_samples": EXPECTED_TRAIN_SAMPLES,
        "test_samples": EXPECTED_TEST_SAMPLES,
        "ranking_metric": "macro_f1",
        "models": results,
        "improvements_over_baselines": improvement_rows,
        "best_model": comparison_df.iloc[0]["model"]
    }

    with open(comparison_json, "w") as file:
        json.dump(
            report,
            file,
            indent=4
        )

    # --------------------------------------------------
    # 9. Completion
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("MODEL COMPARISON COMPLETED")
    print("=" * 75)

    print(
        f"Best model by Macro F1: "
        f"{comparison_df.iloc[0]['model']}"
    )

    print(f"\nComparison CSV: {comparison_csv}")
    print(f"Improvements CSV: {improvement_csv}")
    print(f"Comparison JSON: {comparison_json}")


if __name__ == "__main__":
    generate_comparison()
