from pathlib import Path

from api.core.config import settings
from api.core.exceptions import InvalidDocumentError, ModelNotReadyError
from transformer_nlp.predictor import DistilBertPredictor

class TransformerPredictionService:
    """Service layer for DistilBERT document classification."""

    def __init__(self):
        self.predictor: DistilBertPredictor | None = None
        self.is_loaded = False

    def load_model(self):
        """Load the trained DistilBERT model and tokenizer."""

        predictor = DistilBertPredictor(model_path=settings.transformer_model_path)
        predictor.load()

        self.predictor = predictor
        self.is_loaded = True

        return self
    
    def _ensure_loaded(self):
        if not self.is_loaded or self.predictor is None:
            raise ModelNotReadyError(
                "Transformer prediction model is not loaded."
            )
    
    def predict(self, text: str) -> dict:
        """Predict the category and confidence for one document."""

        self._ensure_loaded()

        try:
            return self.predictor.predict(text)
        except(TypeError, ValueError) as exc:
            raise InvalidDocumentError(str(exc)) from exc

    def predict_batch(self, texts: list[str]) -> list[dict]:
        """Predict categories and confidence scores for multiple documents."""

        self._ensure_loaded()

        try:
            return self.predictor.predict_batch(texts)
        except (TypeError, ValueError) as exc:
            raise InvalidDocumentError(str(exc)) from exc

    def get_model_info(self) -> dict:
        """Return transformer model configuration and readiness."""
        
        self._ensure_loaded()

        return {
            "model_name": "DistilBERT",
            "model_type": "transformer",
            "device": str(self.predictor.device),
            "max_length": self.predictor.max_length,
            "max_batch_size": self.predictor.max_batch_size,
            "categories": list(self.predictor.model.config.id2label.values()),
            "is_loaded": self.is_loaded,
        }