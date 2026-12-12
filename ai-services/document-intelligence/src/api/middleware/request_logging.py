import logging
import time

from fastapi import Request

logger = logging.getLogger(__name__)


async def request_logging_middleware(request: Request, call_next):
    """
    Log incoming HTTP requests, response status codes,
    request processing duration, and unexpected exceptions.
    """

    start_time = time.perf_counter()

    try:
        response = await call_next(request)

        duration = time.perf_counter() - start_time

        logger.info(
            "%s %s | Status: %s | Duration: %.4fs",
            request.method,
            request.url.path,
            response.status_code,
            duration
        )

        return response

    except Exception:
        duration = time.perf_counter() - start_time

        logger.exception(
            "%s %s | Unexpected error | Duration: %.4fs",
            request.method,
            request.url.path,
            duration
        )

        raise
