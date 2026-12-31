
ERROR_422 = {
    "description": "Invalid document or request validation error.",
    "content": {
        "application/json": {
            "schema": {
                "oneOf": [
                    {
                        "$ref": "#/components/schemas/HTTPValidationError"
                    },
                    {
                        "type": "object",
                        "properties": {
                            "detail": {"type": "string"}
                        },
                        "required": ["detail"],
                    },
                ]
            },
            "examples": {
                "invalid_document": {
                    "summary": "Invalid document",
                    "value": {"detail": "Document text cannot be empty."},
                },
                "validation_error": {
                    "summary": "Request validation error",
                    "value": {
                        "detail": [
                            {
                                "loc": ["body", "text"],
                                "msg": "Field required",
                                "type": "missing",
                            }
                        ]
                    },
                },
            },
        }
    },
}

ERROR_413 = {
    "description": "Request body exceeds the maximum allowed size (2 MB).",
    "content": {
        "application/json": {
            "example": {
                "detail": "Request body exceeds the maximum allowed size."
            }
        }
    },
}

ERROR_500 = {
    "description": "Unexpected internal application error.",
    "content": {
        "application/json": {
            "example": {"detail": "Internal server error."}
        }
    },
}

ERROR_503 = {
    "description": "Prediction model is not loaded or available.",
    "content": {
        "application/json": {
            "example": {
                "detail": "Prediction model is not loaded."
            }
        }
    },
}

POST_ERROR_RESPONSES = {
    422: ERROR_422,
    413: ERROR_413,
    500: ERROR_500,
    503: ERROR_503,
}

GET_ERROR_RESPONSES = {
    500: ERROR_500,
    503: ERROR_503,
}
