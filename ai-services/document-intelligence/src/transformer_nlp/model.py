import torch

from transformers import AutoModelForSequenceClassification

from transformer_nlp.labels import LABEL2ID, ID2LABEL

class DistilBertClassifier:
    def __init__(self, model_name: str = "distilbert-base-uncased"):
        self.model_name = model_name
        self.model = None

    def load(self) -> torch.nn.Module:
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=len(LABEL2ID),
            id2label=ID2LABEL,
            label2id=LABEL2ID
        )

        return self.model