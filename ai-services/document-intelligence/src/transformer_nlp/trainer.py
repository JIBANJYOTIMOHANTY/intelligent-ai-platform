import torch

from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_

class DistilBertTrainer:
    def __init__(self, model: torch.nn.Module, learning_rate: float = 2e-5, weight_decay: float = 0.01):
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if weight_decay < 0:
            raise ValueError("Weight decay cannot be negative.")

        self.device = torch.device(
            "mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.model = model.to(self.device)

        self.optimizer = AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)

        print(f"Training device: {self.device}")

    def train_one_epoch(self, train_loader: DataLoader) -> dict:
        self.model.train()

        total_loss = 0.0
        actual_labels = []
        predicted_labels = []

        for batch in train_loader:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            logits = outputs.logits

            loss.backward()

            clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            total_loss += loss.item() * labels.size(0)
            predictions = torch.argmax(logits, dim=1)

            actual_labels.extend(labels.detach().cpu().tolist())
            predicted_labels.extend(predictions.detach().cpu().tolist())

        average_loss = total_loss / len(train_loader.dataset)

        accuracy = accuracy_score(actual_labels, predicted_labels)

        macro_f1 = f1_score(actual_labels, predicted_labels, average="macro")

        return {
            "loss": average_loss,
            "accuracy": accuracy,
            "macro_f1": macro_f1
        }
        
    def evaluate(
        self,
        data_loader: DataLoader
    ) -> dict:
    
        if len(data_loader.dataset) == 0:
            raise ValueError("DataLoader dataset cannot be empty.")

        self.model.eval()

        total_loss = 0.0
        actual_labels = []
        predicted_labels = []

        with torch.no_grad():

            for batch in data_loader:

                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                total_loss += outputs.loss.item() * labels.size(0)

                predictions = torch.argmax(
                    outputs.logits,
                    dim=1
                )

                actual_labels.extend(labels.cpu().tolist())
                predicted_labels.extend(predictions.cpu().tolist())

        average_loss = total_loss / len(data_loader.dataset)

        accuracy = accuracy_score(
            actual_labels,
            predicted_labels
        )

        macro_f1 = f1_score(
            actual_labels,
            predicted_labels,
            average="macro"
        )

        return {
            "loss": average_loss,
            "accuracy": accuracy,
            "macro_f1": macro_f1
        }