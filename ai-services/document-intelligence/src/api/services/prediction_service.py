
from pathlib import Path

from traditional_ml.model_persistance import ModelPersistence


class PredictionService:
    """
    Service responsible for loading the trained model
    and predicting document categories.
    """

    def __init__(self):
        self.model = None
        self.feature_extractor = None
        self.label_encoder = None
        self.is_loaded = False

    def load_model(self):
        """
        Load trained model artifacts from disk.
        """

        project_root = Path(__file__).resolve().parents[3]

        artifact_path = (
            project_root
            / "artifacts"
            / "traditional_ml"
            / "bbc_news_classifier.joblib"
        )

        artifacts = ModelPersistence.load(artifact_path)

        self.model = artifacts["model"]
        self.feature_extractor = artifacts["feature_extractor"]
        self.label_encoder = artifacts["label_encoder"]

        self.is_loaded = True

        print("Prediction model loaded successfully.")

    def predict(self, text: str) -> str:
        """
        Predict the category of a document.
        """

        if not self.is_loaded:
            raise RuntimeError("Model has not been loaded.")

        if not text or not text.strip():
            raise ValueError("Document text cannot be empty.")

        # Convert document into TF-IDF features
        features = self.feature_extractor.transform([text])

        # Predict numeric category
        prediction = self.model.predict(features)

        # Convert numeric category into original label
        category = self.label_encoder.inverse_transform(
            prediction.tolist()
        )[0]

        return category
