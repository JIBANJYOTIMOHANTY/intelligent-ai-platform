from api.core.config import Settings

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