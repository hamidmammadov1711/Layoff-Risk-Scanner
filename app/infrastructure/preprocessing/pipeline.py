import pickle
from pathlib import Path
from typing import Any

import numpy as np

from app.core.exceptions import PreprocessingError, ValidationError
from app.core.schemas.prediction import ModelMetadata


class FeaturePreprocessor:
    """Transforms raw feature dict into model input vector."""

    def __init__(self, metadata: ModelMetadata, scaler_path: Path | None = None) -> None:
        self._metadata = metadata
        self._feature_defs = {feature.name: feature for feature in metadata.features}
        self._feature_names = [feature.name for feature in metadata.features]
        self._scaler = self._load_scaler(scaler_path)

    @staticmethod
    def _load_scaler(scaler_path: Path | None) -> Any | None:
        if scaler_path is None or not scaler_path.exists():
            return None
        with scaler_path.open("rb") as handle:
            return pickle.load(handle)

    @property
    def feature_names(self) -> list[str]:
        return self._feature_names

    def transform(self, features: dict[str, Any]) -> np.ndarray:
        encoded_dict = {name: 0.0 for name in self._metadata.model_features}

        for name in self._feature_names:
            definition = self._feature_defs[name]
            
            if name not in features:
                value = definition.default
            else:
                value = features[name]
                if value is None or (isinstance(value, float) and np.isnan(value)):
                    raise ValidationError(f"Feature '{name}' cannot be null or NaN.")

            if definition.type == "numeric":
                try:
                    num_val = float(value)
                except (ValueError, TypeError) as exc:
                    raise ValidationError(f"Feature '{name}' must be a number.") from exc
                
                min_limit = definition.min if definition.min is not None else float('-inf')
                max_limit = definition.max if definition.max is not None else float('inf')
                if num_val < min_limit or num_val > max_limit:
                    raise ValidationError(
                        f"Feature '{name}' must be between {definition.min} and {definition.max}."
                    )
                if name in encoded_dict:
                    encoded_dict[name] = num_val
            
            elif definition.type == "categorical":
                str_val = str(value)
                if definition.options and str_val not in definition.options:
                    raise ValidationError(
                        f"Feature '{name}' value '{str_val}' must be one of {definition.options}."
                    )
                
                dummy_name = f"{name}_{str_val}"
                if dummy_name in encoded_dict:
                    encoded_dict[dummy_name] = 1.0

        vector = [encoded_dict[name] for name in self._metadata.model_features]
        array = np.array(vector, dtype=np.float32).reshape(1, -1)
        
        if array.shape[1] != self._metadata.input_dim:
            raise PreprocessingError(
                f"Expected {self._metadata.input_dim} features, got {array.shape[1]}."
            )

        if self._scaler is not None:
            array = self._scaler.transform(array)

        return array.astype(np.float32)

