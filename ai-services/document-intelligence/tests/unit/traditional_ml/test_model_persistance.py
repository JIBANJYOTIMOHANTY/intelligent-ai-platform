
from pathlib import Path

import numpy as np
import pytest

from data.label_encoder import CategoryLabelEncoder
from traditional_ml.model_trainer import TraditionalMLTrainer
from traditional_ml.tfidf_vectorizer import TfidfFeatureExtractor
from traditional_ml.model_persistance import ModelPersistence


@pytest.fixture
def trained_artifacts():

    documents = [
        "football team won the championship",
        "players scored goals in the match",
        "company reported increased revenue",
        "business announced its investment strategy"
    ]

    labels = [
        "sport",
        "sport",
        "business",
        "business"
    ]

    label_encoder = CategoryLabelEncoder()

    encoded_labels = label_encoder.fit_transform(labels)

    feature_extractor = TfidfFeatureExtractor(
        ngram_range=(1, 2),
        min_df=1
    )

    features = feature_extractor.fit_transform(documents)

    trainer = TraditionalMLTrainer(
        model_type="linear_svm",
        random_state=42,
        max_iter=1000,
        C=1.0
    )

    trainer.fit(features, encoded_labels)

    return {
        "model": trainer,
        "feature_extractor": feature_extractor,
        "label_encoder": label_encoder,
        "metadata": {
            "model_type": "linear_svm",
            "training_samples": len(documents)
        }
    }


def test_save_model_artifacts(tmp_path, trained_artifacts):

    artifact_path = (
        tmp_path / "artifacts" / "classifier.joblib"
    )

    saved_path = ModelPersistence.save(
        trained_artifacts,
        artifact_path
    )

    assert saved_path.exists()
    assert saved_path == artifact_path


def test_load_model_artifacts(tmp_path, trained_artifacts):

    artifact_path = tmp_path / "classifier.joblib"

    ModelPersistence.save(
        trained_artifacts,
        artifact_path
    )

    loaded_artifacts = ModelPersistence.load(
        artifact_path
    )

    assert "model" in loaded_artifacts
    assert "feature_extractor" in loaded_artifacts
    assert "label_encoder" in loaded_artifacts
    assert "metadata" in loaded_artifacts


def test_predictions_remain_same_after_loading(
    tmp_path,
    trained_artifacts
):

    artifact_path = tmp_path / "classifier.joblib"

    original_model = trained_artifacts["model"]
    feature_extractor = trained_artifacts["feature_extractor"]

    test_documents = [
        "football players won the match",
        "company announced its revenue"
    ]

    test_features = feature_extractor.transform(
        test_documents
    )

    original_predictions = original_model.predict(
        test_features
    )

    ModelPersistence.save(
        trained_artifacts,
        artifact_path
    )

    loaded_artifacts = ModelPersistence.load(
        artifact_path
    )

    loaded_features = loaded_artifacts[
        "feature_extractor"
    ].transform(test_documents)

    loaded_predictions = loaded_artifacts[
        "model"
    ].predict(loaded_features)

    np.testing.assert_array_equal(
        original_predictions,
        loaded_predictions
    )


def test_load_missing_artifact_raises_error(tmp_path):

    artifact_path = tmp_path / "missing.joblib"

    with pytest.raises(FileNotFoundError):
        ModelPersistence.load(artifact_path)


def test_save_missing_required_keys_raises_error(tmp_path):

    artifact_path = tmp_path / "classifier.joblib"

    invalid_artifacts = {
        "model": None
    }

    with pytest.raises(ValueError, match="Missing required artifact keys"):
        ModelPersistence.save(
            invalid_artifacts,
            artifact_path
        )


def test_load_invalid_artifact_structure_raises_error(tmp_path):

    artifact_path = tmp_path / "invalid.joblib"

    import joblib

    joblib.dump(
        {"model": None},
        artifact_path
    )

    with pytest.raises(ValueError, match="Invalid model artifacts"):
        ModelPersistence.load(artifact_path)
