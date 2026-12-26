"""Application configuration for the BigMart Sales Prediction FastAPI backend."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List


BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent


class Settings:
    """Centralized runtime settings loaded from environment variables."""

    def __init__(self) -> None:
        self.app_name: str = os.getenv("APP_NAME", "BigMart Sales Prediction API")
        self.app_version: str = os.getenv("APP_VERSION", "1.0.0")
        self.app_env: str = os.getenv("APP_ENV", "development")

        raw_origins = os.getenv(
            "CORS_ORIGINS",
            "http://localhost:8501,http://127.0.0.1:8501,*",
        )
        self.cors_origins: List[str] = [
            origin.strip() for origin in raw_origins.split(",") if origin.strip()
        ]

        dataset_env = os.getenv("DATASET_PATH", "data/Train.csv")
        dataset_path = Path(dataset_env)
        self.dataset_path: Path = (
            dataset_path if dataset_path.is_absolute() else BACKEND_DIR / dataset_path
        )

        model_dir_env = os.getenv("MODEL_DIR", "ml/models")
        model_dir = Path(model_dir_env)
        self.model_dir: Path = (
            model_dir if model_dir.is_absolute() else BACKEND_DIR / model_dir
        )

        history_env = os.getenv("HISTORY_DB_PATH")
        if history_env:
            self.history_db_path: Path = Path(history_env)
        elif os.getenv("VERCEL") or not os.access(self.model_dir, os.W_OK):
            self.history_db_path = Path("/tmp/bigmart_prediction_history.db")
        else:
            self.history_db_path = self.model_dir / "prediction_history.db"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
