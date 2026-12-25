from torch.utils.data import DataLoader

from transformer_nlp.dataset import BBCTransformerDataset
from transformer_nlp.tokenizer import DistilBertTokenizerWrapper

class BBCTransformerDataLoader:
    def __init__(self, tokenizer: DistilBertTokenizerWrapper, batch_size: int = 24, num_workers: int = 0):
        if batch_size <= 0:
            raise ValueError("Batch size must be greater than zero.")

        if num_workers < 0:
            raise ValueError("num_workers cannot be negative.")

        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.num_workers = num_workers

    def create_loaders(self, train_df, val_df, test_df):
        train_dataset = BBCTransformerDataset(train_df, self.tokenizer)
        val_dataset = BBCTransformerDataset(val_df, self.tokenizer)
        test_dataset = BBCTransformerDataset(test_df, self.tokenizer)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

        return train_loader, val_loader, test_loader