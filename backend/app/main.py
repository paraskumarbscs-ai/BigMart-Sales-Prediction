"""FastAPI application entrypoint for BigMart Sales Prediction."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.routes.prediction import router as prediction_router
from app.services.analytics import DatasetAnalyticsService
from app.services.history import PredictionHistoryService
from ml.predict import BigMartPredictor


def initialize_app_state(app: FastAPI) -> None:
    """Initialize settings, ML predictor, analytics, and history services on app.state."""
    if getattr(app.state, "_initialized", False):
        return

    settings = get_settings()
    predictor = BigMartPredictor(model_dir=settings.model_dir)
    predictor.load()

    analytics = DatasetAnalyticsService(dataset_path=settings.dataset_path)
    if analytics.is_available:
        analytics.load_dataframe()

    history = PredictionHistoryService(db_path=settings.history_db_path)

    app.state.settings = settings
    app.state.predictor = predictor
    app.state.analytics = analytics
    app.state.history = history
    app.state._initialized = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_app_state(app)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Production REST API for BigMart Sales Prediction powered by "
            "Decision Tree and AdaBoost Regression models."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(prediction_router)

    @app.get("/", tags=["System"])
    def root() -> dict:
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "docs_url": "/docs",
            "health_url": "/health",
        }

    return app


app = create_app()
