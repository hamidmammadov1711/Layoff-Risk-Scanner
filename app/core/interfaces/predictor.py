from typing import Protocol

from app.core.schemas.prediction import PredictionRequest, PredictionResult


class IPredictor(Protocol):
    def predict(self, request: PredictionRequest) -> PredictionResult:
        ...

    @property
    def is_ready(self) -> bool:
        ...
