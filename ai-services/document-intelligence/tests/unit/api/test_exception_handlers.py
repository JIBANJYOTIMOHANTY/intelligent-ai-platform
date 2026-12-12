
import asyncio
import json
import logging

from fastapi import FastAPI
from starlette.requests import Request

from api.core.exceptions import (
    InvalidDocumentError,
    ModelNotReadyError,
)

from api.core.exception_handlers import (
    invalid_document_exception_handler,
    model_not_ready_exception_handler,
    unexpected_exception_handler,
    register_exception_handlers,
)


def create_request():
    """Create a mock HTTP request for testing exception handlers."""

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/test",
        "headers": [],
        "query_string": b"",
        "server": ("testserver", 80),
        "client": ("testclient", 50000),
        "scheme": "http",
        "http_version": "1.1",
        "root_path": "",
    }

    return Request(scope)


def test_invalid_document_exception_handler():
    request = create_request()
    exception = InvalidDocumentError("Document text cannot be empty.")

    response = asyncio.run(
        invalid_document_exception_handler(request, exception)
    )

    assert response.status_code == 422
    assert json.loads(response.body) == {
        "detail": "Document text cannot be empty."
    }


def test_model_not_ready_exception_handler():
    request = create_request()
    exception = ModelNotReadyError("Prediction model is not available.")

    response = asyncio.run(
        model_not_ready_exception_handler(request, exception)
    )

    assert response.status_code == 503
    assert json.loads(response.body) == {
        "detail": "Prediction model is not available."
    }


def test_unexpected_exception_handler(caplog):
    request = create_request()

    try:
        raise Exception("Simulated internal failure")
    except Exception as exception:
        with caplog.at_level(logging.ERROR):
            response = asyncio.run(
                unexpected_exception_handler(request, exception)
            )

    assert response.status_code == 500
    assert json.loads(response.body) == {
        "detail": "Internal server error."
    }
    assert "Unhandled application exception" in caplog.text
    assert "Simulated internal failure" in caplog.text


def test_register_exception_handlers():
    app = FastAPI()

    register_exception_handlers(app)

    assert app.exception_handlers[InvalidDocumentError] == (
        invalid_document_exception_handler
    )
    assert app.exception_handlers[ModelNotReadyError] == (
        model_not_ready_exception_handler
    )
    assert app.exception_handlers[Exception] == (
        unexpected_exception_handler
    )
