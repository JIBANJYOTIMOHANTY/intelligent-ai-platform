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

class BatchPredictionRequest(BaseModel):
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="List of documents to classify (maximum 20)."
    )

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, values: list[str]) -> list[str]:
        cleaned_values = []

        for value in values:
            if not value.strip():
                raise ValueError("Documents cannot contain only whitespace.")

            if len(value) > 50_000:
                raise ValueError(
                    "Each document must not exceed 50,000 characters."
                )
            cleaned_values.append(value.strip())

        return cleaned_values

class BatchPredictionResponse(BaseModel):
    predictions: list["PredictionResponse"]

class ModelInfoResponse(BaseModel):
    model_name: str
    model_type: str
    feature_extractor: str
    categories: list[str]
    is_loaded: bool

class PredictionDetailsResponse(BaseModel):
    predicted_category: str = Field(
        ...,
        description="Predicted document category"
    )

    decision_scores: dict[str, float] = Field(
        ...,
        description="LinearSVC decision scores for each category. These are not probabilities."
    )


class TransformerPredictionResponse(BaseModel):
    """Response containing a DistilBERT prediction and probabilities."""

    predicted_category: str
    confidence: float
    probabilities: dict[str, float]


class TransformerBatchPredictionResponse(BaseModel):
    """Response containing multiple DistilBERT predictions."""

    predictions: list[TransformerPredictionResponse]


class TransformerModelInfoResponse(BaseModel):
    """Information about the loaded DistilBERT model."""

    model_name: str
    model_type: str
    device: str
    max_length: int
    max_batch_size: int
    categories: list[str]
    is_loaded: bool
