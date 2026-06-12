from typing import Any

from pydantic import BaseModel, Field


class FeatureDefinition(BaseModel):
    name: str
    type: str
    label: str
    min: float | None = None
    max: float | None = None
    default: float | int | str
    step: float | None = 1.0
    options: list[str] | None = None



class ModelMetadata(BaseModel):
    version: str
    model_name: str
    input_dim: int
    output_dim: int
    class_labels: list[str]
    model_features: list[str] = Field(default_factory=list)
    preprocessing: dict[str, Any]
    features: list[FeatureDefinition]



class SchemaResponse(BaseModel):
    version: str
    class_labels: list[str]
    features: list[FeatureDefinition]


class PredictionRequest(BaseModel):
    features: dict[str, float | int | str] = Field(..., min_length=1)



class ClassPrediction(BaseModel):
    class_name: str
    confidence: float


class PredictionResult(BaseModel):
    request_id: str
    prediction: ClassPrediction
    probabilities: dict[str, float]


class ErrorResponse(BaseModel):
    error: str
    code: str
    request_id: str | None = None
    detail: str | None = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
