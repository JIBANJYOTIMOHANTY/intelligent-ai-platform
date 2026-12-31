from pydantic import BaseModel, Field, field_validator


# --------------------------------------------------
# Request schemas
# --------------------------------------------------

class PredictionRequest(BaseModel):
    """Request for classifying a single document."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=50_000,
        description="Document text to classify. Maximum 50,000 characters.",
        examples=[
            "The football team won the championship after scoring three goals."
        ],
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(
                "Document text can't contain only whitespace."
            )

        return value.strip()


class BatchPredictionRequest(BaseModel):
    """Request for classifying multiple documents."""

    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Documents to classify. Provide between 1 and 20 documents.",
        examples=[
            [
                "The football team won the championship.",
                "Artificial intelligence is transforming technology.",
                "The government announced new economic policies.",
            ]
        ],
    )

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, values: list[str]) -> list[str]:
        cleaned_values = []

        for value in values:
            if not value.strip():
                raise ValueError(
                    "Documents cannot contain only whitespace."
                )

            if len(value) > 50_000:
                raise ValueError(
                    "Each document must not exceed 50,000 characters."
                )

            cleaned_values.append(value.strip())

        return cleaned_values


# --------------------------------------------------
# Traditional ML response schemas
# --------------------------------------------------

class PredictionResponse(BaseModel):
    """Response containing a traditional ML prediction."""

    predicted_category: str = Field(
        ...,
        description="Predicted document category.",
        examples=["sport"],
    )


class BatchPredictionResponse(BaseModel):
    """Response containing multiple traditional ML predictions."""

    predictions: list[PredictionResponse] = Field(
        ...,
        description="Predictions corresponding to the submitted documents.",
    )


class ModelInfoResponse(BaseModel):
    """Information about the loaded traditional ML model."""

    model_name: str = Field(
        ...,
        description="Name of the classification model.",
    )
    model_type: str = Field(
        ...,
        description="Type of machine learning model.",
    )
    feature_extractor: str = Field(
        ...,
        description="Text feature extraction technique.",
    )
    categories: list[str] = Field(
        ...,
        description="Document categories supported by the model.",
    )
    is_loaded: bool = Field(
        ...,
        description="Whether the model has been loaded successfully.",
    )


class PredictionDetailsResponse(BaseModel):
    """Response containing prediction and LinearSVC decision scores."""

    predicted_category: str = Field(
        ...,
        description="Predicted document category.",
        examples=["sport"],
    )

    decision_scores: dict[str, float] = Field(
        ...,
        description=(
            "LinearSVC decision scores for each category. "
            "These are not probabilities."
        ),
    )


# --------------------------------------------------
# Transformer response schemas
# --------------------------------------------------

class TransformerPredictionResponse(BaseModel):
    """Response containing a DistilBERT prediction and probabilities."""

    predicted_category: str = Field(
        ...,
        description="Predicted document category.",
        examples=["sport"],
    )

    confidence: float = Field(
        ...,
        ge=0,
        le=1,
        description=(
            "Softmax probability assigned to the predicted category."
        ),
        examples=[0.9159],
    )

    probabilities: dict[str, float] = Field(
        ...,
        description=(
            "Softmax probability distribution across all supported "
            "document categories."
        ),
    )


class TransformerBatchPredictionResponse(BaseModel):
    """Response containing multiple DistilBERT predictions."""

    predictions: list[TransformerPredictionResponse] = Field(
        ...,
        description="Transformer predictions for the submitted documents.",
    )


class TransformerModelInfoResponse(BaseModel):
    """Information about the loaded DistilBERT model."""

    model_name: str = Field(
        ...,
        description="Name of the transformer model.",
        examples=["DistilBERT"],
    )

    model_type: str = Field(
        ...,
        description="Model architecture type.",
        examples=["transformer"],
    )

    device: str = Field(
        ...,
        description="Inference device used by the model.",
        examples=["mps"],
    )

    max_length: int = Field(
        ...,
        description="Maximum token sequence length.",
        examples=[256],
    )

    max_batch_size: int = Field(
        ...,
        description="Maximum number of documents per batch.",
        examples=[32],
    )

    categories: list[str] = Field(
        ...,
        description="Document categories supported by the model.",
    )

    is_loaded: bool = Field(
        ...,
        description="Whether the transformer model is loaded.",
        examples=[True],
    )