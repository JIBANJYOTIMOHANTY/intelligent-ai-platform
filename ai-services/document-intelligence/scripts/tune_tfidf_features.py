from data.dataset_loader import BBCDatasetLoader
from data.label_encoder import CategoryLabelEncoder

from traditional_ml.model_trainer import TraditionalMLTrainer
from traditional_ml.tfidf_vectorizer import TfidfFeatureExtractor
from traditional_ml.model_evaluator import ModelEvaluator

def main():
    loader = BBCDatasetLoader()
    dataset = loader.load_dataset()

    train_df, val_df, test_df = loader.split_dataset(
        dataset,
        random_state=42
    )

    X_train_text = train_df['text'].tolist()
    X_val_text = val_df['text'].tolist()

    y_train_labels = train_df['category'].tolist()
    y_val_labels = val_df['category'].tolist()

    label_encoder = CategoryLabelEncoder()

    y_train = label_encoder.fit_transform(y_train_labels)
    y_val = label_encoder.transform(y_val_labels)

    labels = list(range(len(label_encoder.classes_)))
    target_names = list(label_encoder.classes_)

    configurations = [
        {"min_df" : 1, "max_features" : None},
        {"min_df" : 2, "max_features" : None},
        {"min_df" : 3, "max_features" : None},

        {"min_df" : 1, "max_features" : 50000},
        {"min_df" : 1, "max_features" : 100000},

        {"min_df" : 2, "max_features" : 50000},
        {"min_df" : 2, "max_features" : 100000},

        {"min_df" : 3, "max_features" : 50000},
        {"min_df" : 3, "max_features" : 100000},
    ]

    evaluator = ModelEvaluator()
    results = []

    for config in configurations:
        print(
            f"\nExperiment: min_df={config['min_df']}, "
            f"max_features={config['max_features']}"
        )

        feature_extractor = TfidfFeatureExtractor(
            ngram_range=(1, 2),
            min_df=config['min_df'],
            max_features=config['max_features']
        )

        X_train = feature_extractor.fit_transform(X_train_text)
        X_val = feature_extractor.transform(X_val_text)

        trainer = TraditionalMLTrainer(
            model_type="linear_svm",
            random_state=42,
            max_iter=5000,
            C=2.0
        )

        trainer.fit(X_train, y_train)

        predictions = trainer.predict(X_val)

        metrics = evaluator.evaluate(
            y_val,
            predictions,
            labels,
            target_names
        )

        result = {
            "min_df" : config['min_df'],
            "max_features" : config['max_features'],
            "actual_features" : feature_extractor.vocabulary_size,
            "accuracy" : metrics['accuracy'],
            "macro_f1" : metrics['f1_macro'],
            "weighted_f1" : metrics['f1_weighted']
        }

        results.append(result)

        print("Actual features:", result["actual_features"])
        print(f"Accuracy: {result['accuracy']:.4f}")
        print(f"Macro F1: {result['macro_f1']:.4f}")
        print(f"Weighted F1: {result['weighted_f1']:.4f}")

        results.sort(
            key = lambda result : result['macro_f1'],
            reverse=True
        )

        print("\n" + "=" * 75)
        print("TF-IDF FEATURE TUNING RESULTS")
        print("=" * 75)

        for result in results:
            print(
            f"min_df={result['min_df']}, "
            f"max_features={result['max_features']}, "
            f"actual_features={result['actual_features']}, "
            f"accuracy={result['accuracy']:.4f}, "
            f"macro_f1={result['macro_f1']:.4f}"
        )

    print("\nBest configuration:")
    print(results[0])

if __name__ == "__main__":
    main()