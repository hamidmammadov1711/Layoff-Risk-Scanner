import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.bootstrap import build_container, reset_container
from app.config.settings import Settings
from app.core.exceptions import ValidationError
from app.core.schemas.prediction import PredictionRequest
from app.infrastructure.ml.loader import load_metadata, load_model
from app.infrastructure.ml.model import LayoffRiskMLP
from app.infrastructure.preprocessing.pipeline import FeaturePreprocessor
from app.main import create_app

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def settings() -> Settings:
    return Settings(
        model_path=PROJECT_ROOT / "model" / "best_layoff_risk_model.pth",
        metadata_path=PROJECT_ROOT / "model" / "metadata.json",
        log_dir=PROJECT_ROOT / "logs" / "test",
        debug=True,
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    reset_container()
    build_container(settings)
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client
    reset_container()


def test_model_forward_shape() -> None:
    model = LayoffRiskMLP()
    output = model(torch.randn(2, 46))
    assert output.shape == (2, 3)


def test_load_model_checkpoint(settings: Settings) -> None:
    model = load_model(settings.model_path)
    assert isinstance(model, LayoffRiskMLP)


def test_metadata_has_46_features(settings: Settings) -> None:
    metadata = load_metadata(settings.metadata_path)
    assert metadata.input_dim == 46
    assert len(metadata.features) == 13
    assert len(metadata.class_labels) == 3


def test_preprocessor_validation(settings: Settings) -> None:
    metadata = load_metadata(settings.metadata_path)
    preprocessor = FeaturePreprocessor(metadata)
    defaults = {feature.name: feature.default for feature in metadata.features}
    vector = preprocessor.transform(defaults)
    assert vector.shape == (1, 46)

    with pytest.raises(ValidationError):
        preprocessor.transform({"Age": 9999})


def test_predictor_returns_probabilities(settings: Settings) -> None:
    container = build_container(settings)
    metadata = container.metadata
    defaults = {feature.name: feature.default for feature in metadata.features}
    result = container.predictor.predict(PredictionRequest(features=defaults))

    assert result.prediction.class_name in metadata.class_labels
    assert 0.0 <= result.prediction.confidence <= 1.0
    assert set(result.probabilities.keys()) == set(metadata.class_labels)
    assert np.isclose(sum(result.probabilities.values()), 1.0, atol=1e-5)


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True


def test_schema_endpoint(client: TestClient) -> None:
    response = client.get("/api/v1/schema")
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["features"]) == 13


def test_predict_endpoint(client: TestClient, settings: Settings) -> None:
    metadata = load_metadata(settings.metadata_path)
    defaults = {feature.name: feature.default for feature in metadata.features}
    response = client.post("/api/v1/predict", json={"features": defaults})
    assert response.status_code == 200
    payload = response.json()
    assert "prediction" in payload
    assert "probabilities" in payload


def test_predict_invalid_payload(client: TestClient) -> None:
    response = client.post("/api/v1/predict", json={"features": {"Age": 9999}})
    assert response.status_code == 422
    payload = response.json()
    assert payload["code"] in {"validation_error", "request_validation_error"}



def test_index_page(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "LAYOFF_RISK_SCANNER" in response.text
