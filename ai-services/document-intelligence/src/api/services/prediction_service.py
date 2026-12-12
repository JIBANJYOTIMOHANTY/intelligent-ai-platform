import logging

from traditional_ml.model_persistance import ModelPersistence
from api.core.config import settings

from api.core.exceptions import (
    InvalidDocumentError,
    ModelNotReadyError
)

logger = logging.getLogger(__name__)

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

        try:
            artifacts = ModelPersistence.load(settings.model_artifact_path)

            self.model = artifacts["model"]
            self.feature_extractor = artifacts["feature_extractor"]
            self.label_encoder = artifacts["label_encoder"]

            self.is_loaded = True

            logger.info("Prediction model loaded successfully.")
            
        except Exception:
            logger.exception("Failed to load prediction model.")
            raise

    def predict(self, text: str) -> str:
        """
        Predict the category of a document.
        """

        if not self.is_loaded:
            raise ModelNotReadyError("Prediction model is not available.")

        if not text or not text.strip():
            raise InvalidDocumentError("Document text cannot be empty.")

        # Convert document into TF-IDF features
        features = self.feature_extractor.transform([text])

        # Predict numeric category
        prediction = self.model.predict(features)

        # Convert numeric category into original label
        category = self.label_encoder.inverse_transform(
            prediction.tolist()
        )[0]

        return category

    def predict_batch(self, texts: list[str]) -> list[str]:
        """
        Predict categories for multiple documents.
        """

        if not self.is_loaded:
            raise ModelNotReadyError("Prediction model is not available.")

        if not texts:
            raise InvalidDocumentError("At least one document is required.")

        if any(not text or not text.strip() for text in texts):
            raise InvalidDocumentError("Documents cannot contain only whitespace.")

        features = self.feature_extractor.transform(texts)

        predictions = self.model.predict(features)

        categories = self.label_encoder.inverse_transform(predictions.tolist())

        return list(categories)

    def get_model_info(self) -> dict:
        """
        Return metadata about the loaded prediction model.
        """

        if not self.is_loaded:
            raise ModelNotReadyError("Prediction model is not available.")

        return {
            "model_name": type(self.model.model).__name__,
            "model_type": self.model.model_type,
            "feature_extractor": type(self.feature_extractor).__name__,
            "categories": list(self.label_encoder.classes_),
            "is_loaded": self.is_loaded
        }

    def predict_with_scores(self, text: str) -> dict:
        """
        Predict a document category and return decision scores for every category.
        """

        if not self.is_loaded:
            raise ModelNotReadyError("Prediction model is not available.")

        if not text or not text.strip():
            raise InvalidDocumentError("Document text cannot be empty.")

        features = self.feature_extractor.transform([text])

        prediction = self.model.predict(features)
        predicted_category = self.label_encoder.inverse_transform(prediction.tolist())[0]

        scores = self.model.model.decision_function(features)[0]
        class_ids = self.model.model.classes_
        
        categories = self.label_encoder.inverse_transform(class_ids)
        decision_scores = {
            category: round(float(score), 4)
            for category, score in zip(categories, scores)
        }

        return {
            "predicted_category": predicted_category,
            "decision_scores": decision_scores
        }