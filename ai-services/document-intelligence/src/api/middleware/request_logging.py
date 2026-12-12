
import logging
import time
from uuid import UUID, uuid4

from fastapi import Request

logger = logging.getLogger(__name__)


def get_request_id(request: Request) -> str:
    """
    Get the request ID from the client.
    Generate a new UUID if the ID is missing or invalid.
    """

    incoming_request_id = request.headers.get("X-Request-ID")

    if incoming_request_id:
        try:
            return str(UUID(incoming_request_id))
        except ValueError:
            pass

    return str(uuid4())


async def request_logging_middleware(request: Request, call_next):
    """
    Log HTTP requests with request ID, response status,
    processing duration, and unexpected exceptions.
    """

    start_time = time.perf_counter()

    request_id = get_request_id(request)

    request.state.request_id = request_id

    try:
        response = await call_next(request)

        duration = time.perf_counter() - start_time

        response.headers["X-Request-ID"] = request_id

        logger.info(
            "Request ID: %s | %s %s | Status: %s | Duration: %.4fs",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            duration
        )

        return response

    except Exception:
        duration = time.perf_counter() - start_time

        logger.exception(
            "Request ID: %s | %s %s | Unexpected error | Duration: %.4fs",
            request_id,
            request.method,
            request.url.path,
            duration
        )

        raise
