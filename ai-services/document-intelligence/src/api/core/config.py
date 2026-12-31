from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]

class Settings(BaseSettings):
    """
    Centralized application configuration.
    """

    app_name: str = "Document Intelligence API"
    app_version: str = "1.0.0"
    app_description: str = "AI-powered document classification service"

    cors_origins: list[str] = [
        "http://localhost:4200"
    ]

    model_artifact_path: Path = Field(
        default= (
            PROJECT_ROOT
            / "artifacts"
            / "traditional_ml"
            / "bbc_news_classifier.joblib"
        )
    )

    transformer_model_path: Path = Field(
        default=(
            PROJECT_ROOT
            / "artifacts"
            / "transformer"
            / "distilbert_bbc_best"
        )
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding='utf-8',
        extra="ignore"
    )

settings = Settings()