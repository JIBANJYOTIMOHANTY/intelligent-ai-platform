import logging

from fastapi import Request
from fastapi.responses import JSONResponse

from api.core.exceptions import InvalidDocumentError, ModelNotReadyError

logger = logging.getLogger(__name__)

async def invalid_document_exception_handler(request: Request, exc: InvalidDocumentError):
    """
    Handle invalid document errors.
    """

    return JSONResponse(
        status_code=422,
        content={
            "detail": str(exc)
        }
    )

async def model_not_ready_exception_handler(request: Request, exc: ModelNotReadyError):
    """
    Handle model availability errors.
    """

    return JSONResponse(
        status_code=503,
        content={
            "detail": str(exc)
        }
    )

async def unexpected_exception_handler(request: Request, exc: Exception):
    """
    Handle unexpected application errors.
    """

    logger.error(
        "Unhandled application exception",
        exc_info=(type(exc), exc, exc.__traceback__)
    )

    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error."
        },
        headers={
            "X-Request-ID": getattr(
                request.state, 
                "request_id", 
                "unknown"
            )
        }
    )

def register_exception_handlers(app):
    """
    Register application-wide exception handlers.
    """

    app.add_exception_handler(InvalidDocumentError, invalid_document_exception_handler)
    app.add_exception_handler(ModelNotReadyError, model_not_ready_exception_handler)
    app.add_exception_handler(Exception, unexpected_exception_handler)