from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from api.services.prediction_service import PredictionService
from api.services.transformer_prediction_service import (
    TransformerPredictionService,
)
from api.routes.transformer_prediction import (
    router as transformer_prediction_router,
)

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

    # Load traditional ML model.
    prediction_service = PredictionService()
    prediction_service.load_model()
    app.state.prediction_service = prediction_service

    logger.info("Traditional ML model loaded successfully.")

    # Load DistilBERT transformer model.
    transformer_prediction_service = TransformerPredictionService()
    transformer_prediction_service.load_model()
    app.state.transformer_prediction_service = (
        transformer_prediction_service
    )

    logger.info("Transformer model loaded successfully.")
    logger.info("Document Intelligence API started successfully.")

    yield

    logger.info("Document Intelligence API shutting down.")


app = FastAPI(
    title=settings.app_name,
    description="""

        # Document Intelligence API

        An AI-powered document classification service supporting
        traditional machine learning and transformer-based NLP.

        ## Available models

        ### 1. Traditional ML — TF-IDF + LinearSVC
        - Lightweight text classification.
        - Supports single and batch predictions.
        - Provides decision scores for individual predictions.
        - Decision scores are not probabilities.

        ### 2. Transformer — Fine-tuned DistilBERT
        - Context-aware document classification.
        - Supports single and batch predictions.
        - Returns confidence and class probabilities.
        - Uses Apple MPS, CUDA, or CPU depending on availability.

        ## Supported categories

        - Business
        - Entertainment
        - Politics
        - Sport
        - Technology

        ## Usage

        Use the prediction endpoints to classify documents.
        Use model information endpoints to inspect loaded models.
        Use health and readiness endpoints to monitor service availability.

        Maximum batch size: 20 documents.
        Maximum document length: 50,000 characters.


    """,
    lifespan=lifespan,
    version=settings.app_version,
    openapi_tags=[
        {
            "name": "Prediction",
            "description": (
                "Traditional ML document classification using "
                "TF-IDF and LinearSVC."
            ),
        },
        {
            "name": "Transformer Prediction",
            "description": (
                "Context-aware document classification using "
                "fine-tuned DistilBERT."
            ),
        },
    ],
    contact={
        "name": "Document Intelligence API",
    },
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
app.include_router(transformer_prediction_router)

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


@app.get("/ready/transformer")
def transformer_readiness_check(request: Request):
    """
    Check whether the transformer prediction model is loaded.
    """

    transformer_service = getattr(
        request.app.state,
        "transformer_prediction_service",
        None,
    )

    if (
        transformer_service is None
        or not transformer_service.is_loaded
    ):
        raise HTTPException(
            status_code=503,
            detail="Transformer prediction model is not loaded.",
        )

    return {
        "status": "ready",
        "transformer_model_loaded": True,
    }
