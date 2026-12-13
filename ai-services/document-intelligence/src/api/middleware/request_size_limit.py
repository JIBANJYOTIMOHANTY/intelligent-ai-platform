from starlette.responses import JSONResponse

class RequestSizeLimitMiddleware:
    """
    Limit the maximum size of incoming HTTP request bodies.
    """
