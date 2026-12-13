from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from api.services.prediction_service import PredictionService
from api.core.config import settings 
from api.routes.prediction import router as prediction_router

from api.core.logging_config import configure_logging
from api.core.exception_handlers import register_exception_handlers

from api.middleware.request_logging import request_logging_middleware
from api.middleware.request_size_limit import RequestSizeLimitMiddleware

from fastapi.middleware.cors import CORSMiddleware

import logging

configure_logging()
logger = logging.getLogger(__name__)
 
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application startup and shutdown.
    """

    # Application startup
    prediction_service = PredictionService()
    prediction_service.load_model()

    app.state.prediction_service = prediction_service

    logger.info("Document Intelligence API started successfully.")

    yield

    # Application shutdown
    logger.info("Document Intelligence API shutting down.")

app = FastAPI(
    title=settings.app_name,
    description=settings.app_description,
    version=settings.app_version,
    lifespan=lifespan
)

app.add_middleware(
    RequestSizeLimitMiddleware,
    max_body_size=2 * 1024 * 1024
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

app.middleware("http")(request_logging_middleware)
register_exception_handlers(app)
app.include_router(prediction_router)

@app.get("/")
def root():
    return {
        "message": "Document Intelligence API is running",
        "status": "healthy"
    }

@app.get("/health")
def health_check():
    """
    Check whether the API process is running.
    """

    return {
        "status": "healthy"
    }

@app.get("/ready")
def readiness_check(request: Request):
    """
    Check whether the prediction model is loaded.
    """

    prediction_service = getattr(
        request.app.state,
        "prediction_service",
        None
    )

    if prediction_service is None or not prediction_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Prediction Model is not loaded."
        )

    return {
        "status": "ready",
        "model_loaded": True
    }