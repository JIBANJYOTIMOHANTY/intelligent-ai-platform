
from data.dataset_loader import BBCDatasetLoader

from transformer_nlp.tokenizer import DistilBertTokenizerWrapper
from transformer_nlp.data_loader import BBCTransformerDataLoader


def main():

    # 1. Load the original BBC dataset
    dataset_loader = BBCDatasetLoader()

    dataframe = dataset_loader.load_dataset()

    print("\nOriginal Dataset")
    print("----------------")
    print(f"Total records: {len(dataframe)}")
    print(dataframe["category"].value_counts())

    # 2. Split into train, validation and test
    train_df, val_df, test_df = dataset_loader.split_dataset(
        dataframe,
        random_state=42
    )

    print("\nDataset Splits")
    print("--------------")
    print(f"Training records: {len(train_df)}")
    print(f"Validation records: {len(val_df)}")
    print(f"Test records: {len(test_df)}")

    # 3. Initialize DistilBERT tokenizer
    tokenizer = DistilBertTokenizerWrapper(
        model_name="distilbert-base-uncased",
        max_length=256
    )

    # 4. Create Transformer DataLoaders
    transformer_loader = BBCTransformerDataLoader(
        tokenizer=tokenizer,
        batch_size=24,
        num_workers=0
    )

    train_loader, val_loader, test_loader = (
        transformer_loader.create_loaders(
            train_df,
            val_df,
            test_df
        )
    )

    # 5. Verify DataLoader sizes
    print("\nDataLoader Information")
    print("----------------------")
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")

    # 6. Inspect one training batch
    batch = next(iter(train_loader))

    print("\nTraining Batch")
    print("--------------")
    print(f"Input IDs shape: {batch['input_ids'].shape}")
    print(f"Attention mask shape: {batch['attention_mask'].shape}")
    print(f"Labels shape: {batch['labels'].shape}")

    print(f"\nInput IDs dtype: {batch['input_ids'].dtype}")
    print(f"Attention mask dtype: {batch['attention_mask'].dtype}")
    print(f"Labels dtype: {batch['labels'].dtype}")

    print(f"\nLabels in first batch: {batch['labels'].tolist()}")

    print("\nTransformer data pipeline verification completed!")


if __name__ == "__main__":
    main()
