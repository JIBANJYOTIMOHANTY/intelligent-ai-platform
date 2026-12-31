
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "transformer"
    / "test_predictions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "transformer"

OUTPUT_PATH = OUTPUT_DIR / "misclassified_predictions.csv"

TEXT_PREVIEW_LENGTH = 500


def main():

    # --------------------------------------------------
    # 1. Load predictions
    # --------------------------------------------------

    print("Loading test predictions...")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {INPUT_PATH}"
        )

    prediction_df = pd.read_csv(INPUT_PATH)

    required_columns = {
        "text",
        "category",
        "predicted_category",
        "confidence",
        "is_correct"
    }

    missing_columns = required_columns - set(prediction_df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print(f"Total test records: {len(prediction_df)}")

    # --------------------------------------------------
    # 2. Separate correct and incorrect predictions
    # --------------------------------------------------

    incorrect_df = prediction_df[
        ~prediction_df["is_correct"].astype(bool)
    ].copy()

    correct_df = prediction_df[
        prediction_df["is_correct"].astype(bool)
    ].copy()

    print(f"Correct predictions: {len(correct_df)}")
    print(f"Incorrect predictions: {len(incorrect_df)}")

    if incorrect_df.empty:
        print("\nNo misclassified articles found!")
        return

    # --------------------------------------------------
    # 3. Sort errors by confidence
    # --------------------------------------------------

    incorrect_df = incorrect_df.sort_values(
        by="confidence",
        ascending=False
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 4. Display misclassified articles
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("MISCLASSIFIED ARTICLES")
    print("=" * 70)

    for index, row in incorrect_df.iterrows():

        print(f"\nError #{index + 1}")

        print(f"Actual category:    {row['category']}")
        print(f"Predicted category: {row['predicted_category']}")
        print(f"Confidence:         {row['confidence']:.4f}")

        text = str(row["text"]).replace("\n", " ")

        preview = text[:TEXT_PREVIEW_LENGTH]

        if len(text) > TEXT_PREVIEW_LENGTH:
            preview += "..."

        print(f"Article preview: {preview}")

        print("-" * 70)

    # --------------------------------------------------
    # 5. Category-wise error analysis
    # --------------------------------------------------

    print("\nCATEGORY-WISE ERROR COUNTS")
    print("=" * 70)

    category_errors = (
        incorrect_df
        .groupby("category")
        .size()
        .rename("error_count")
        .sort_values(ascending=False)
    )

    print(category_errors.to_string())

    # --------------------------------------------------
    # 6. Actual versus predicted category combinations
    # --------------------------------------------------

    print("\nACTUAL VS PREDICTED CATEGORY")
    print("=" * 70)

    confusion_summary = (
        incorrect_df
        .groupby(["category", "predicted_category"])
        .size()
        .reset_index(name="error_count")
        .sort_values("error_count", ascending=False)
    )

    print(confusion_summary.to_string(index=False))

    # --------------------------------------------------
    # 7. Compare confidence scores
    # --------------------------------------------------

    print("\nCONFIDENCE ANALYSIS")
    print("=" * 70)

    print(
        f"Average confidence (correct): "
        f"{correct_df['confidence'].mean():.4f}"
    )

    print(
        f"Average confidence (incorrect): "
        f"{incorrect_df['confidence'].mean():.4f}"
    )

    print(
        f"Highest confidence among errors: "
        f"{incorrect_df['confidence'].max():.4f}"
    )

    print(
        f"Lowest confidence among errors: "
        f"{incorrect_df['confidence'].min():.4f}"
    )

    # --------------------------------------------------
    # 8. Save misclassified articles
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    incorrect_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 70)
    print("ERROR ANALYSIS COMPLETED")
    print("=" * 70)

    print(f"Misclassified records saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
