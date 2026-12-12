import logging
from fastapi import APIRouter, HTTPException, Request

from api.schemas.prediction import PredictionRequest, PredictionResponse, BatchPredictionRequest, BatchPredictionResponse, ModelInfoResponse, PredictionDetailsResponse

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1",
    tags=['Prediction']
)

@router.post("/predict", response_model=PredictionResponse)
def predict_document(payload: PredictionRequest, request: Request):
    """
    Predict the category of the submitted document.
    """

    prediction_service = request.app.state.prediction_service

    if not prediction_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available."
        )

    try:
        category = prediction_service.predict(payload.text)
        return PredictionResponse(predicted_category=category)
    
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        ) from exc

    except Exception:
        logger.exception("Unexpected error occurred during prediction")
        raise HTTPException(
            status_code=500, 
            detail="Internal prediction error."
        ) from None

@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest, request: Request):
    
    prediction_service = request.app.state.prediction_service
    
    if not prediction_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available."
        )

    try:
        categories = prediction_service.predict_batch(payload.texts)
        return BatchPredictionResponse(
            predictions=[
                PredictionResponse(predicted_category=category)
                for category in categories
            ]
        )
        
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
        
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
        
    except Exception:
        logger.exception("Unexpected error occurred during batch prediction")
        raise HTTPException(
            status_code=500,
            detail="Internal prediction error."
        ) from None

@router.get("/model/info", response_model=ModelInfoResponse)
def get_model_info(request: Request):
    
    prediction_service = request.app.state.prediction_service

    try:
        return prediction_service.get_model_info()

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        ) from exc

@router.post("/predict/details", response_model=PredictionDetailsResponse)
def predict_document_details(payload: PredictionRequest, request: Request):
    """
    Predict a document category and return decision scores.
    """

    prediction_service = request.app.state.prediction_service

    if not prediction_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available."
        )

    try:
        result = prediction_service.predict_with_scores(payload.text)
        return PredictionDetailsResponse(**result)

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        ) from exc

    except Exception:
        logger.exception(
            "Unexpected error occurred during detailed prediction"
        )

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error."
        ) from None