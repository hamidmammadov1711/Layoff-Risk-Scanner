from dataclasses import dataclass

from app.config.settings import Settings, get_settings
from app.core.interfaces.predictor import IPredictor
from app.core.schemas.prediction import ModelMetadata
from app.infrastructure.logging.jsonl_logger import JsonlLogger, LoggerFactory
from app.infrastructure.ml.loader import load_metadata, load_model
from app.infrastructure.ml.predictor import TorchPredictor
from app.infrastructure.preprocessing.pipeline import FeaturePreprocessor


@dataclass
class AppContainer:
    settings: Settings
    metadata: ModelMetadata
    predictor: IPredictor
    loggers: LoggerFactory


_container: AppContainer | None = None


def build_container(settings: Settings | None = None) -> AppContainer:
    settings = settings or get_settings()
    loggers = LoggerFactory(settings.log_dir)

    metadata = load_metadata(settings.metadata_path)
    model = load_model(settings.model_path)
    preprocessor = FeaturePreprocessor(metadata, settings.scaler_path)
    predictor = TorchPredictor(model, preprocessor, metadata.class_labels)

    loggers.app.info(
        "startup",
        "Application container initialized",
        model_path=str(settings.model_path),
        feature_count=metadata.input_dim,
    )

    return AppContainer(
        settings=settings,
        metadata=metadata,
        predictor=predictor,
        loggers=loggers,
    )


def get_container() -> AppContainer:
    global _container
    if _container is None:
        _container = build_container()
    return _container


def reset_container() -> None:
    global _container
    _container = None
