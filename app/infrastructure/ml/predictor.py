import uuid

import numpy as np
import torch

from app.core.exceptions import DomainError, PredictionError
from app.core.interfaces.preprocessor import IPreprocessor
from app.core.schemas.prediction import ClassPrediction, PredictionRequest, PredictionResult
from app.infrastructure.ml.model import LayoffRiskMLP


class TorchPredictor:
    def __init__(
        self,
        model: LayoffRiskMLP,
        preprocessor: IPreprocessor,
        class_labels: list[str],
    ) -> None:
        self._model = model
        self._preprocessor = preprocessor
        self._class_labels = class_labels
        self._ready = True

    @property
    def is_ready(self) -> bool:
        return self._ready

    def predict(self, request: PredictionRequest) -> PredictionResult:
        if not self._ready:
            raise PredictionError("Model is not ready.")

        request_id = str(uuid.uuid4())
        try:
            features = self._preprocessor.transform(request.features)
            tensor = torch.from_numpy(features)
            with torch.no_grad():
                logits = self._model(tensor)
                probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]

            prob_map = {
                label: float(prob)
                for label, prob in zip(self._class_labels, probabilities, strict=True)
            }
            best_idx = int(np.argmax(probabilities))
            best_label = self._class_labels[best_idx]
            confidence = float(probabilities[best_idx])

            return PredictionResult(
                request_id=request_id,
                prediction=ClassPrediction(class_name=best_label, confidence=confidence),
                probabilities=prob_map,
            )
        except DomainError:
            raise
        except Exception as exc:
            raise PredictionError(f"Prediction failed: {exc}") from exc
