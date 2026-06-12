import json
from pathlib import Path

from app.core.exceptions import ModelLoadError
from app.core.schemas.prediction import ModelMetadata
from app.infrastructure.ml.model import LayoffRiskMLP


def load_metadata(path: Path) -> ModelMetadata:
    if not path.exists():
        raise ModelLoadError(f"Metadata file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return ModelMetadata.model_validate(payload)


def load_model(checkpoint_path: Path) -> LayoffRiskMLP:
    if not checkpoint_path.exists():
        raise ModelLoadError(f"Model checkpoint not found: {checkpoint_path}")

    import torch

    model = LayoffRiskMLP()
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict)
    model.eval()
    return model
