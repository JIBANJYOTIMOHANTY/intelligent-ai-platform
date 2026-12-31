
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
        device: str | None = None,
        max_batch_size: int = 32,
    ):

        self.model_path = Path(model_path)

        if (
            not isinstance(max_length, int)
            or isinstance(max_length, bool)
            or max_length <= 0
        ):
            raise ValueError("max_length must be a positive integer.")

        if (
            not isinstance(max_batch_size, int)
            or isinstance(max_batch_size, bool)
            or max_batch_size <= 0
        ):
            raise ValueError("max_batch_size must be a positive integer.")

        self.max_length = max_length
        self.max_batch_size = max_batch_size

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

    # --------------------------------------------------
    # Model loading
    # --------------------------------------------------

    def load(self):

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model directory not found: {self.model_path}"
            )

        if not self.model_path.is_dir():
            raise ValueError(
                f"Model path must be a directory: {self.model_path}"
            )

        model_loader = DistilBertClassifier(
            model_name=str(self.model_path)
        )

        model = model_loader.load()
        model.to(self.device)
        model.eval()

        tokenizer = DistilBertTokenizerWrapper(
            model_name=str(self.model_path),
            max_length=self.max_length,
        )

        # Assign only after both components load successfully.
        self.model = model
        self.tokenizer = tokenizer

        return self

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    def _ensure_loaded(self):

        if self.model is None or self.tokenizer is None:
            raise RuntimeError(
                "Predictor is not loaded. Call load() first."
            )

    @staticmethod
    def _validate_text(text: str) -> str:

        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        text = text.strip()

        if not text:
            raise ValueError("Input text cannot be empty.")

        return text

    def _validate_batch(self, texts: list[str]) -> list[str]:

        if not isinstance(texts, list):
            raise TypeError("Batch input must be a list of strings.")

        if not texts:
            raise ValueError("Batch input cannot be empty.")

        if len(texts) > self.max_batch_size:
            raise ValueError(
                f"Batch size {len(texts)} exceeds the maximum "
                f"allowed batch size of {self.max_batch_size}."
            )

        return [
            self._validate_text(text)
            for text in texts
        ]

    # --------------------------------------------------
    # Prediction formatting
    # --------------------------------------------------

    def _format_prediction(self, probabilities: torch.Tensor) -> dict:

        predicted_id = int(torch.argmax(probabilities).item())

        predicted_category = ID2LABEL[predicted_id]

        confidence = float(
            probabilities[predicted_id].item()
        )

        all_probabilities = {
            ID2LABEL[class_id]: float(probabilities[class_id].item())
            for class_id in range(len(ID2LABEL))
        }

        return {
            "predicted_category": predicted_category,
            "confidence": confidence,
            "probabilities": all_probabilities,
        }

    # --------------------------------------------------
    # Model output validation
    # --------------------------------------------------

    def _validate_logits(
        self,
        logits: torch.Tensor,
        expected_batch_size: int,
    ):

        expected_shape = (
            expected_batch_size,
            len(ID2LABEL),
        )

        if logits.ndim != 2 or tuple(logits.shape) != expected_shape:
            raise RuntimeError(
                f"Unexpected model output shape: {tuple(logits.shape)}. "
                f"Expected: {expected_shape}."
            )

        if not torch.isfinite(logits).all():
            raise RuntimeError(
                "Model produced non-finite logits."
            )

    # --------------------------------------------------
    # Single prediction
    # --------------------------------------------------

    def predict(self, text: str) -> dict:

        self._ensure_loaded()

        text = self._validate_text(text)

        encoded = self.tokenizer.encode(text)

        input_ids = encoded["input_ids"].to(self.device)

        attention_mask = encoded["attention_mask"].to(self.device)

        with torch.inference_mode():

            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            self._validate_logits(
                outputs.logits,
                expected_batch_size=1,
            )

            probabilities = F.softmax(
                outputs.logits,
                dim=1,
            )[0]

        return self._format_prediction(probabilities)

    # --------------------------------------------------
    # Batch prediction
    # --------------------------------------------------

    def predict_batch(self, texts: list[str]) -> list[dict]:

        self._ensure_loaded()

        texts = self._validate_batch(texts)

        encoded = self.tokenizer.encode_batch(texts)

        input_ids = encoded["input_ids"].to(self.device)

        attention_mask = encoded["attention_mask"].to(self.device)

        with torch.inference_mode():

            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            self._validate_logits(
                outputs.logits,
                expected_batch_size=len(texts),
            )

            probabilities = F.softmax(
                outputs.logits,
                dim=1,
            )

        return [
            self._format_prediction(row)
            for row in probabilities
        ]
