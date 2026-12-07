from fastapi import APIRouter, HTTPException, Request

from api.schemas.prediction import PredictionRequest, PredictionResponse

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