
from pathlib import Path
import joblib

artifact_path = Path(
    "artifacts/traditional_ml/bbc_news_classifier.joblib"
)

if not artifact_path.exists():
    raise FileNotFoundError(artifact_path)

bundle = joblib.load(artifact_path)

print("Artifact type:", type(bundle))

if isinstance(bundle, dict):

    print("\nArtifact keys:")

    for key, value in bundle.items():

        print(f"\n{key}: {type(value)}")

        if isinstance(value, dict):
            print("Nested keys:", list(value.keys()))

    trainer = bundle.get("trainer")
    feature_extractor = bundle.get("feature_extractor")
    label_encoder = bundle.get("label_encoder")

else:
    print("\nArtifact contents:", bundle)

    trainer = None
    feature_extractor = None
    label_encoder = None


if trainer is not None:

    print("\nTrainer details:")
    print("Model type:", trainer.model_type)
    print("Fitted:", trainer.is_fitted)
    print("Classifier:", type(trainer.model))

if feature_extractor is not None:

    print("\nFeature extractor:")
    print(type(feature_extractor))

if label_encoder is not None:

    print("\nLabel classes:")
    print(label_encoder.classes_)
