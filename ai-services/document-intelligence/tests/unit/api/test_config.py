from api.core.config import Settings
from pathlib import Path

def test_default_cors_origins():
    config = Settings(_env_file=None)

    assert config.cors_origins == [
        "http://localhost:4200"
    ]

def test_custom_cors_origins():
    config = Settings(
        _env_file=None,
        cors_origins=[
            "http://localhost:4200",
            "https://app.example.com"
        ]
    )

    assert config.cors_origins == [
        "http://localhost:4200",
        "https://app.example.com"
    ]

def test_cors_origins_from_environment(monkeypatch):
    monkeypatch.setenv(
        "CORS_ORIGINS",
        '["http://localhost:4200","https://app.example.com"]'
    )

    config = Settings(_env_file=None)

    assert config.cors_origins == [
        "http://localhost:4200",
        "https://app.example.com"
    ]

def test_default_transformer_model_path():

    config = Settings(_env_file=None)

    assert config.transformer_model_path == (
        config.transformer_model_path.parent
        / "distilbert_bbc_best"
    )

    assert config.transformer_model_path.name == "distilbert_bbc_best"


def test_custom_transformer_model_path():

    custom_path = "/tmp/custom-transformer-model"

    config = Settings(
        _env_file=None,
        transformer_model_path=custom_path
    )

    assert config.transformer_model_path == Path(custom_path)


def test_transformer_model_path_from_environment(monkeypatch):

    custom_path = "/tmp/env-transformer-model"

    monkeypatch.setenv(
        "TRANSFORMER_MODEL_PATH",
        custom_path
    )

    config = Settings(_env_file=None)

    assert config.transformer_model_path == Path(custom_path)