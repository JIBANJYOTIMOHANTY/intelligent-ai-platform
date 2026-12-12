class InvalidDocumentError(ValueError):
    """
    Raised when the submitted document is invalid.
    """

class ModelNotReadyError(RuntimeError):
    """
    Raised when the prediction model is not available.
    """
    