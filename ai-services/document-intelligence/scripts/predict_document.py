
import argparse
from pathlib import Path

from traditional_ml.model_persistance import ModelPersistence


def load_model():
    """
    Load trained model, TF-IDF feature extractor,
    and label encoder from saved artifacts.
    """

    project_root = Path(__file__).resolve().parents[1]

    artifact_path = (
        project_root
        / "artifacts"
        / "traditional_ml"
        / "bbc_news_classifier.joblib"
    )

    artifacts = ModelPersistence.load(artifact_path)

    return (
        artifacts["model"],
        artifacts["feature_extractor"],
        artifacts["label_encoder"]
    )


def predict_document(text: str) -> str:
    """
    Predict the category of a given document.
    """

    if not text or not text.strip():
        raise ValueError("Document text cannot be empty.")

    # Load trained components
    trainer, feature_extractor, label_encoder = load_model()

    # Convert document into TF-IDF features
    features = feature_extractor.transform([text])

    # Predict numeric category
    prediction = trainer.predict(features)

    # Convert numeric category into original label
    category = label_encoder.inverse_transform(
        prediction.tolist()
    )[0]

    return category


def main():
    parser = argparse.ArgumentParser(
        description="BBC News document classification"
    )

    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Document text to classify"
    )

    args = parser.parse_args()

    category = predict_document(args.text)

    print("\nClassification Result")
    print("-" * 40)
    print("Predicted category:", category)


if __name__ == "__main__":
    main()
