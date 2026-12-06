from pydantic import BaseModel, Field

class PredictionRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        description="Document text to classify"
    )

class PredictionResponse(BaseModel):
    predicted_category: str = Field(
        ...,
        description="Predicted Document Category"
    )