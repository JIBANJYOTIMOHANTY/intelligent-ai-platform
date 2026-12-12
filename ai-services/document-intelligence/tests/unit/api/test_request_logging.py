
import logging

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from api.middleware.request_logging import request_logging_middleware
from api.core.exception_handlers import register_exception_handlers

from uuid import UUID

def create_test_app():
    app = FastAPI()

    app.middleware("http")(request_logging_middleware)

    register_exception_handlers(app)

    @app.get("/test")
    def test_endpoint():
        return {"message": "Success"}

    @app.get("/not-found")
    def not_found_endpoint():
        raise HTTPException(
            status_code=404,
            detail="Resource not found"
        )

    @app.get("/internal-error")
    def internal_error_endpoint():
        raise RuntimeError("Simulated internal failure")

    return app


def test_request_logging_success(caplog):
    app = create_test_app()
    client = TestClient(app)

    with caplog.at_level(logging.INFO):
        response = client.get("/test")

    assert response.status_code == 200
    assert response.json() == {"message": "Success"}

    assert "GET /test" in caplog.text
    assert "Status: 200" in caplog.text
    assert "Duration:" in caplog.text


def test_request_logging_error_response(caplog):
    app = create_test_app()
    client = TestClient(app)

    with caplog.at_level(logging.INFO):
        response = client.get("/not-found")

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Resource not found"
    }

    assert "GET /not-found" in caplog.text
    assert "Status: 404" in caplog.text

def test_request_logging_duration(caplog):
    app = create_test_app()
    client = TestClient(app)

    with caplog.at_level(logging.INFO):
        response = client.get("/test")

    assert response.status_code == 200
    assert "Duration:" in caplog.text

    log_message = [
        record.message
        for record in caplog.records
        if "Duration:" in record.message
    ]

    assert len(log_message) == 1

    duration = float(
        log_message[0].split("Duration: ")[1].replace("s", "")
    )

    assert duration >= 0

def test_request_logging_unexpected_exception(caplog):
    app = create_test_app()
    client = TestClient(app, raise_server_exceptions=False)

    with caplog.at_level(logging.ERROR):
        response = client.get("/internal-error")

    assert response.status_code == 500

    assert "GET /internal-error" in caplog.text
    assert "Unexpected error" in caplog.text
    assert "Simulated internal failure" in caplog.text


def test_request_id_generated_when_missing():
    app = create_test_app()
    client = TestClient(app)

    response = client.get("/test")

    request_id = response.headers["X-Request-ID"]

    # Verify that the generated ID is a valid UUID.
    UUID(request_id)


def test_client_request_id_is_reused():
    app = create_test_app()
    client = TestClient(app)

    request_id = "550e8400-e29b-41d4-a716-446655440000"

    response = client.get(
        "/test",
        headers={"X-Request-ID": request_id}
    )

    assert response.headers["X-Request-ID"] == request_id


def test_invalid_request_id_is_replaced():
    app = create_test_app()
    client = TestClient(app)

    response = client.get(
        "/test",
        headers={"X-Request-ID": "invalid-id"}
    )

    generated_id = response.headers["X-Request-ID"]

    assert generated_id != "invalid-id"
    UUID(generated_id)


def test_request_id_in_unexpected_error_log(caplog):
    app = create_test_app()
    client = TestClient(app, raise_server_exceptions=False)

    request_id = "550e8400-e29b-41d4-a716-446655440000"

    with caplog.at_level(logging.ERROR):
        response = client.get(
            "/internal-error",
            headers={"X-Request-ID": request_id}
        )

    assert response.status_code == 500
    assert request_id in caplog.text
    assert "Unexpected error" in caplog.text

def test_request_id_in_unexpected_error_response():
    app = create_test_app()
    client = TestClient(app, raise_server_exceptions=False)

    request_id = "550e8400-e29b-41d4-a716-446655440000"

    response = client.get(
        "/internal-error",
        headers={"X-Request-ID": request_id}
    )

    assert response.status_code == 500
    assert response.headers["X-Request-ID"] == request_id
    assert response.json() == {
        "detail": "Internal server error."
    }
