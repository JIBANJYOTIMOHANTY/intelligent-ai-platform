from fastapi import APIRouter, Request

from api.schemas.prediction import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelInfoResponse,
    PredictionDetailsResponse
)
from api.core.openapi import POST_ERROR_RESPONSES, GET_ERROR_RESPONSES

router = APIRouter(
    prefix="/api/v1",
    tags=["Prediction"]
)


@router.post("/predict", response_model=PredictionResponse, responses=POST_ERROR_RESPONSES)
def predict_document(payload: PredictionRequest, request: Request):
    """
    Predict the category of the submitted document.
    """

    prediction_service = request.app.state.prediction_service

    category = prediction_service.predict(payload.text)

    return PredictionResponse(predicted_category=category)


@router.post("/predict/batch", response_model=BatchPredictionResponse, responses=POST_ERROR_RESPONSES)
def predict_batch(payload: BatchPredictionRequest, request: Request):
    """
    Predict categories for multiple documents.
    """

    prediction_service = request.app.state.prediction_service

    categories = prediction_service.predict_batch(payload.texts)

    return BatchPredictionResponse(
        predictions=[
            PredictionResponse(predicted_category=category)
            for category in categories
        ]
    )


@router.get("/model/info", response_model=ModelInfoResponse, responses=GET_ERROR_RESPONSES)
def get_model_info(request: Request):
    """
    Retrieve information about the loaded prediction model.
    """

    prediction_service = request.app.state.prediction_service

    return prediction_service.get_model_info()


@router.post("/predict/details", response_model=PredictionDetailsResponse, responses=POST_ERROR_RESPONSES)
def predict_document_details(payload: PredictionRequest, request: Request):
    """
    Predict a document category and return decision scores.
    """

    prediction_service = request.app.state.prediction_service

    result = prediction_service.predict_with_scores(payload.text)

    return PredictionDetailsResponse(**result)
