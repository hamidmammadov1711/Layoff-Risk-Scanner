from fastapi import APIRouter, Depends, Request

from app.api.middleware.rate_limit import limiter
from app.bootstrap import AppContainer, get_container
from app.config.settings import get_settings
from app.core.schemas.prediction import (
    HealthResponse,
    PredictionRequest,
    PredictionResult,
    SchemaResponse,
)

router = APIRouter(prefix="/api/v1", tags=["v1"])


def get_app_container() -> AppContainer:
    return get_container()


@router.get("/schema", response_model=SchemaResponse)
def get_schema(container: AppContainer = Depends(get_app_container)) -> SchemaResponse:
    metadata = container.metadata
    return SchemaResponse(
        version=metadata.version,
        class_labels=metadata.class_labels,
        features=metadata.features,
    )


@router.post("/predict", response_model=PredictionResult)
@limiter.limit(get_settings().rate_limit)
def predict(
    request: Request,
    payload: PredictionRequest,
    container: AppContainer = Depends(get_app_container),
) -> PredictionResult:
    result = container.predictor.predict(payload)
    container.loggers.audit.info(
        "prediction",
        "Layoff risk prediction completed",
        request_id=result.request_id,
        correlation_id=getattr(request.state, "correlation_id", result.request_id),
        predicted_class=result.prediction.class_name,
        confidence=result.prediction.confidence,
    )
    return result
