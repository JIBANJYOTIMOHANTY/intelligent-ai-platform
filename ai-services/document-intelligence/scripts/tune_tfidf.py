from data.dataset_loader import BBCDatasetLoader
from data.label_encoder import LabelEncoder

from traditional_ml.tfidf_vectorizer import TfidfFeatureExtractor
from traditional_ml.model_trainer import TraditionalMLTrainer
from traditional_ml.model_evaluator import ModelEvaluator

def main():
    dataset_loader = BBCDatasetLoader()
    dataset = dataset_loader.load_dataset()

    train_df, val_df, test_df = dataset_loader.split_dataset(dataset, random_state=42)

    X_train_text = train_df['text'].tolist()
    X_val_text = val_df['text'].tolist()

    y_train_labels = train_df['category'].tolist()
    y_val_labels = val_df['category'].tolist()

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_labels)
    y_val = label_encoder.transform(y_val_labels)

    labels = list(range(len(label_encoder.classes_)))
    target_names = list(label_encoder.classes_)

    ngram_configurations = [
        (1, 1),
        (1, 2)
    ]

    evaluator = ModelEvaluator()
    results = []

    for ngram_range in ngram_configurations:
        print(f"\nExperiment: ngram_range={ngram_range}")
        print("-" * 50)

        feature_extractor = TfidfFeatureExtractor(ngram_range=ngram_range)
        
        X_train = feature_extractor.fit_transform(X_train_text)
        X_val = feature_extractor.transform(X_val_text)

        print("Training feature shape:", X_train.shape)
        print("Validation feature shape:", X_val.shape)

        trainer = TraditionalMLTrainer(
            model_type='linear_svm',
            random_state=42,
            max_iter=1000
        )

        trainer.fit(X_train, y_train)
        predictions = trainer.predict(X_val)

        metrics = evaluator.evaluate(y_val, predictions, labels, target_names)

        result = {
            "ngram_range": ngram_range,
            "vocabulary_size": feature_extractor.vocabulary_size,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["f1_macro"],
            "weighted_f1": metrics["f1_weighted"]
        }

        results.append(result)

        print(f"Accuracy : {result['accuracy']:.4f}")
        print(f"Macro F1 : {result['macro_f1']:.4f}")
        print(f"Weighted F1 : {result['weighted_f1']:.4f}")

        best_result = max(
            results, 
            key = lambda result : result['macro_f1']
        )

        print("\n" + "=" * 50)
        print("TF-IDF TUNING RESULTS")
        print("=" * 50)

        for result in results:
            print(
                f"ngram_range={result['ngram_range']}, "
                f"features={result['vocabulary_size']}, "
                f"macro_f1={result['macro_f1']:.4f}"
            )

        print("\nBest Configuration:")
        print(best_result)

if __name__=="__main__":
    main()