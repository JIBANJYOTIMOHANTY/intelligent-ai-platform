
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from api.middleware.request_size_limit import RequestSizeLimitMiddleware


def create_test_app(max_body_size=1024):
    app = FastAPI()

    app.add_middleware(
        RequestSizeLimitMiddleware,
        max_body_size=max_body_size
    )

    @app.post("/test")
    async def test_endpoint(request: Request):
        body = await request.body()
        return {"size": len(body)}

    return app


def test_request_size_limit_allows_valid_request():
    client = TestClient(create_test_app())

    response = client.post(
        "/test",
        content=b"a" * 512
    )

    assert response.status_code == 200
    assert response.json()["size"] == 512


def test_request_size_limit_rejects_oversized_request():
    client = TestClient(create_test_app())

    response = client.post(
        "/test",
        content=b"a" * 1025
    )

    assert response.status_code == 413
    assert response.json()["detail"] == (
        "Request body exceeds the maximum allowed size."
    )


def test_request_size_limit_accepts_exact_limit():
    client = TestClient(create_test_app())

    response = client.post(
        "/test",
        content=b"a" * 1024
    )

    assert response.status_code == 200
    assert response.json()["size"] == 1024


def test_request_size_limit_rejects_chunked_request_without_content_length():
    client = TestClient(create_test_app())

    def body_chunks():
        yield b"a" * 600
        yield b"b" * 425

    response = client.post(
        "/test",
        content=body_chunks()
    )

    assert response.status_code == 413
