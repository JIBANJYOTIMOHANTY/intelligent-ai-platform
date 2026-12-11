from pydantic import BaseModel, Field, field_validator

class PredictionRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=50_000,
        description="Document text to classify"
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Document text can't contain only whitespace.")
        
        return value.strip()

class PredictionResponse(BaseModel):
    predicted_category: str = Field(
        ...,
        description="Predicted Document Category"
    )