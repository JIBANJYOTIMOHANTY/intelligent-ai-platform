from fastapi import APIRouter, Request
from api.core.openapi import GET_ERROR_RESPONSES, POST_ERROR_RESPONSES

from api.schemas.prediction import (
    BatchPredictionRequest,
    TransformerBatchPredictionResponse,
    TransformerModelInfoResponse,
    TransformerPredictionResponse,
    PredictionRequest
)

router = APIRouter(
    prefix="/api/v1/transformer",
    tags=["Transformer Prediction"],
)

@router.post("/predict", response_model=TransformerPredictionResponse, responses=POST_ERROR_RESPONSES)
def predict_transformer(payload: PredictionRequest, request: Request):
    """Classify one document using the fine-tuned DistilBERT model."""

    service = request.app.state.transformer_prediction_service

    return service.predict(payload.text)

@router.post("/predict/batch", response_model=TransformerBatchPredictionResponse, responses=POST_ERROR_RESPONSES)
def predict_transformer_batch(payload: BatchPredictionRequest, request: Request):
    """Classify multiple documents using DistilBERT."""

    service = request.app.state.transformer_prediction_service

    predictions = service.predict_batch(payload.texts)

    return {
        "predictions" : predictions
    }

@router.get("/model/info", response_model=TransformerModelInfoResponse, responses=GET_ERROR_RESPONSES)
def get_transformer_model_info(request: Request):
    """Return information about the loaded DistilBERT model."""

    service = request.app.state.transformer_prediction_service

    return service.get_model_info()