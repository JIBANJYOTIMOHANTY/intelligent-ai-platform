import pandas as pd
import torch

from torch.utils.data import Dataset
from transformer_nlp.tokenizer import DistilBertTokenizerWrapper

class BBCTransformerDataset(Dataset):
    LABEL_MAPPING = {
        "business" : 0,
        "entertainment" : 1,
        "politics" : 2,
        "sport" : 3,
        "tech" : 4
    }

    def __init__(self, dataframe : pd.DataFrame, tokenizer: DistilBertTokenizerWrapper):
        if dataframe.empty:
            raise ValueError("Dataset cannot be empty.")

        required_columns = {"text", "category"}

        if not required_columns.issubset(dataframe.columns):
            raise ValueError(
                f"DataFrame must contain columns: {required_columns}"
            )

        if dataframe[['text', 'category']].isnull().any().any():
            raise ValueError("Dataset contains missing values.")

        texts = dataframe['text'].tolist()
        categories = dataframe["category"].tolist()

        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("All article texts must be non-empty strings.")

        if not all(isinstance(category, str) for category in categories):
            raise ValueError("All categories must be strings.")

        unknown_categories = set(categories) - set(self.LABEL_MAPPING)

        if unknown_categories:
            raise ValueError(
                f"Unknown categories found: {unknown_categories}"
            )

        self.tokenizer = tokenizer

        self.labels = torch.tensor(
            [self.LABEL_MAPPING[category] for category in categories],
            dtype=torch.long
        )

        self.encodings = self.tokenizer.encode_batch(texts)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][index],
            "attention_mask": self.encodings["attention_mask"][index],
            "labels": self.labels[index]
        }