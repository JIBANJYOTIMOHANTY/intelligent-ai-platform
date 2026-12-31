
import pytest

from api.main import app


@pytest.fixture(scope="module")
def openapi_schema():
    return app.openapi()


POST_ENDPOINTS = [
    "/api/v1/predict",
    "/api/v1/predict/batch",
    "/api/v1/predict/details",
    "/api/v1/transformer/predict",
    "/api/v1/transformer/predict/batch",
]

GET_ENDPOINTS = [
    "/api/v1/model/info",
    "/api/v1/transformer/model/info",
]


@pytest.mark.parametrize("path", POST_ENDPOINTS)
def test_post_endpoints_document_error_responses(openapi_schema, path):
    responses = openapi_schema["paths"][path]["post"]["responses"]

    assert {"200", "422", "413", "500", "503"}.issubset(responses)


@pytest.mark.parametrize("path", GET_ENDPOINTS)
def test_get_endpoints_document_error_responses(openapi_schema, path):
    responses = openapi_schema["paths"][path]["get"]["responses"]

    assert {"200", "500", "503"}.issubset(responses)


def test_request_size_error_documentation(openapi_schema):
    response = openapi_schema["paths"][
        "/api/v1/predict"
    ]["post"]["responses"]["413"]

    assert "2 MB" in response["description"]


def test_invalid_document_error_documentation(openapi_schema):
    response = openapi_schema["paths"][
        "/api/v1/predict"
    ]["post"]["responses"]["422"]

    assert "Invalid document" in response["description"]


def test_internal_server_error_documentation(openapi_schema):
    response = openapi_schema["paths"][
        "/api/v1/transformer/predict"
    ]["post"]["responses"]["500"]

    assert "internal application error" in response["description"].lower()


def test_model_not_ready_error_documentation(openapi_schema):
    response = openapi_schema["paths"][
        "/api/v1/transformer/model/info"
    ]["get"]["responses"]["503"]

    assert "not loaded" in response["description"]
