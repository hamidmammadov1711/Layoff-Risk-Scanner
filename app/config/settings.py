from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Layoff Risk Scanner"
    app_version: str = "1.0.0"
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = 8000

    model_path: Path = Field(default=PROJECT_ROOT / "model" / "best_layoff_risk_model.pth")
    metadata_path: Path = Field(default=PROJECT_ROOT / "model" / "metadata.json")
    scaler_path: Path | None = Field(default=None)

    log_dir: Path = Field(default=PROJECT_ROOT / "logs")
    rate_limit: str = "30/minute"
    max_request_body_bytes: int = 65536
    cors_origins: list[str] = Field(default_factory=lambda: ["http://127.0.0.1:8000", "http://localhost:8000"])


@lru_cache
def get_settings() -> Settings:
    return Settings()
