from starlette.responses import JSONResponse

class RequestSizeLimitMiddleware:
    """
    Limit the maximum size of incoming HTTP request bodies.
    """

    def __init__(self, app, max_body_size: int = 2 * 1024 * 1024):
        self.app = app
        self.max_body_size = max_body_size
    
    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return 

        content_length = next(
            (
                value.decode('latin-1')
                for name, value in scope['headers']
                if name.lower() == b"content-length"
            ),
            None
        )

        if content_length is not None:
            try:
                if int(content_length) > self.max_body_size:
                    await self._send_payload_too_large(scope, receive, send)
                    return

            except ValueError:
                pass
        
        body = bytearray()

        while True:
            message = await receive()

            if message['type'] == "http.disconnect":
                return

            body.extend(message.get("body", b""))

            if len(body) > self.max_body_size:
                await self._send_payload_too_large(scope, receive, send)
                return

            if not message.get("more_body", False):
                break
        
        body_sent = False

        async def receive_with_body():
            nonlocal body_sent

            if not body_sent:
                body_sent = True
                return {
                    "type": "http.request",
                    "body": bytes(body),
                    "more_body": False
                }
            
            return await receive()
        
        await self.app(scope, receive_with_body, send)
    
    async def _send_payload_too_large(self, scope, receive, send):
        response = JSONResponse(
            status_code=413,
            content={
                "detail": "Request body exceeds the maximum allowed size."
            }
        )

        await response(scope, receive, send)