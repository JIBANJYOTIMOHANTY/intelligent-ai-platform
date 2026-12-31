from pathlib import Path

import torch
import torch.nn.functional as F

from transformer_nlp.labels import ID2LABEL
from transformer_nlp.model import DistilBertClassifier
from transformer_nlp.tokenizer import DistilBertTokenizerWrapper

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "transformer"
    / "distilbert_bbc_best"
)

class DistilBertPredictor:
    
    def __init__(
        self, 
        model_path: str | Path = DEFAULT_MODEL_PATH,
        max_length: int = 256,
        device: str | None = None
    ):
        self.model_path = Path(model_path)
        self.max_length = max_length

        if max_length <= 0:
            raise ValueError("max_length must be greater than zero.")

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        
        self.device = torch.device(device)

        self.model = None
        self.tokenizer = None

    def load(self):
        """
        Load the fine-tuned model and tokenizer.
        """

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model directory not found: {self.model_path}"
            )

        print(f"Loading model from: {self.model_path}")
        print(f"Inference device: {self.device}")

        model_loader = DistilBertClassifier(model_name=str(self.model_path))

        self.model = model_loader.load()

        self.model.to(self.device)
        self.model.eval()

        self.tokenizer = DistilBertTokenizerWrapper(
            model_name=str(self.model_path),
            max_length=self.max_length
        )

        print("Model and tokenizer loaded successfully.")

        return self

    def _ensure_loaded(self):
        if self.model is None or self.tokenizer is None:
            raise RuntimeError(
                "Predictor is not loaded. Call load() first."
            )

    def _format_prediction(self, probabilities):
        """
        Convert model probabilities into a readable result.
        """

        predicted_id = int(torch.argmax(probabilities).item())
        predicted_category = ID2LABEL[predicted_id]
        confidence = float(probabilities[predicted_id].item())

        all_probabilities = {
            ID2LABEL[class_id] : float(probabilities[class_id].item())
            for class_id in range(len(ID2LABEL))
        }

        return {
            "predicted_category": predicted_category,
            "confidence": confidence,
            "probabilities": all_probabilities
        }
    
    def predict(self, text: str) -> dict:
        """
        Predict the category of a single news article.
        """

        self._ensure_loaded()

        encoded = self.tokenizer.encode(text)

        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        with torch.inference_mode():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probabilities = F.softmax(outputs.logits, dim=1)[0]

        return self._format_prediction(probabilities)

    def predict_batch(self, texts: list[str]) -> list[dict]:
        """
        Predict categories for multiple news articles.
        """

        self._ensure_loaded()

        encoded = self.tokenizer.encode_batch(texts)
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        with torch.inference_mode():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probabilities = F.softmax(outputs.logits, dim=1)

        results = [
            self._format_prediction(row)
            for row in probabilities
        ]
        
        return results