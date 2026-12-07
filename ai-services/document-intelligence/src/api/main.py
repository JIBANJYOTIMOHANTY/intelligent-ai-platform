from api.services.prediction_service import PredictionService
from contextlib import asynccontextmanager
from fastapi import FastAPI
 
from api.routes.prediction import router as prediction_router
 
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application startup and shutdown.
    """

    # Application startup
    prediction_service = PredictionService()
    prediction_service.load_model()

    app.state.prediction_service = prediction_service

    print("Document Intelligence API started successfully.")

    yield

    # Application shutdown
    print("Document Intelligence API shutting down.")

app = FastAPI(
    title="Document Intelligence API",
    description="AI-powered document classification service",
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(prediction_router)

@app.get("/")
def root():
    return {
        "message": "Document Intelligence API is running",
        "status": "healthy"
    }