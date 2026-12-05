import pandas as pd

from data.dataset_loader import BBCDatasetLoader
from data.label_encoder import CategoryLabelEncoder

from traditional_ml.model_trainer import TraditionalMLTrainer
from traditional_ml.model_evaluator import ModelEvaluator
from traditional_ml.tfidf_vectorizer import TfidfFeatureExtractor

import joblib
from pathlib import Path

def main():
    loader = BBCDatasetLoader()
    dataset = loader.load_dataset()

    train_df, val_df, test_df = loader.split_dataset(dataset, random_state=42)

    train_val_df = pd.concat([train_df, val_df], ignore_index=True)

    X_train_val_text = train_val_df['text'].tolist()
    X_test_text = test_df['text'].tolist()

    y_train_val_labels = train_val_df['category'].tolist()
    y_test_labels = test_df['category'].tolist()

    print("Training + validation samples:", len(X_train_val_text))
    print("Test samples:", len(X_test_text))

    label_encoder = CategoryLabelEncoder()
    
    y_train_val = label_encoder.fit_transform(y_train_val_labels)
    y_test = label_encoder.transform(y_test_labels)

    labels = list(range(len(label_encoder.classes_)))
    target_names = list(label_encoder.classes_)

    feature_extractor = TfidfFeatureExtractor(
        ngram_range=(1, 2),
        min_df=3
    )

    X_train_val = feature_extractor.fit_transform(X_train_val_text)
    X_test = feature_extractor.transform(X_test_text)

    print("\nTF-IDF feature extraction completed.")
    print("Training feature shape:", X_train_val.shape)
    print("Testing feature shape:", X_test.shape)
    print("Vocabulary size:", feature_extractor.vocabulary_size)

    trainer = TraditionalMLTrainer(
        model_type="linear_svm",
        random_state=42,
        max_iter=5000,
        C=2.0
    )

    trainer.fit(X_train_val, y_train_val)

    print("\nFinal model training completed.")

    project_root = Path(__file__).resolve().parents[1]

    artifact_dir = project_root / "artifacts" / "traditional_ml"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    artifact_path = artifact_dir / "bbc_news_classifier.joblib"

    model_artifacts = {
        "model": trainer,
        "feature_extractor": feature_extractor,
        "label_encoder": label_encoder,
        "metadata": {
            "model_type": "linear_svm",
            "C": 2.0,
            "ngram_range": (1, 2),
            "min_df": 3,
            "max_features": None,
            "training_samples": X_train_val.shape[0],
            "feature_count": feature_extractor.vocabulary_size,
            "classes": target_names
        }
    }

    joblib.dump(model_artifacts, artifact_path)

    if not artifact_path.exists():
        raise RuntimeError("Model artifact saving failed.")

    print("\nModel artifacts saved successfully.")
    print("Artifact path:", artifact_path)


    predictions = trainer.predict(X_test)

    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate(
        y_test,
        predictions,
        labels,
        target_names
    )

    print("\n" + "=" * 50)
    print("FINAL TEST RESULTS")
    print("=" * 50)

    for metric_name in [
        "accuracy",
        "precision_macro",
        "precision_weighted",
        "recall_macro",
        "recall_weighted",
        "f1_macro",
        "f1_weighted"
    ]:
        print(
            f"{metric_name}: "
            f"{metrics[metric_name]:.4f}"
        )

    print("\nClassification Report:")
    print(metrics["classification_report"])

    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])

if __name__ == "__main__":
    main()