
from pathlib import Path
from typing import Any

import joblib


class ModelPersistence:
    """
    Save and load trained machine-learning artifacts.
    """

    REQUIRED_KEYS = {
        "model",
        "feature_extractor",
        "label_encoder",
        "metadata"
    }

    @classmethod
    def save(
        cls,
        artifacts: dict[str, Any],
        artifact_path: str | Path
    ) -> Path:

        missing_keys = cls.REQUIRED_KEYS - artifacts.keys()

        if missing_keys:
            raise ValueError(
                f"Missing required artifact keys: {missing_keys}"
            )

        path = Path(artifact_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(artifacts, path)

        return path

    @classmethod
    def load(
        cls,
        artifact_path: str | Path
    ) -> dict[str, Any]:

        path = Path(artifact_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {path}"
            )

        artifacts = joblib.load(path)

        if not isinstance(artifacts, dict):
            raise ValueError(
                "Invalid model artifact format. Expected a dictionary."
            )

        missing_keys = cls.REQUIRED_KEYS - artifacts.keys()

        if missing_keys:
            raise ValueError(
                f"Invalid model artifacts. Missing keys: {missing_keys}"
            )

        return artifacts
