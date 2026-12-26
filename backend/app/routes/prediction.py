"""FastAPI route definitions for BigMart Sales Prediction."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status

from app.schemas.prediction import (
    BulkPredictionResponse,
    HealthResponse,
    PredictionInput,
    PredictionResponse,
)
from ml.preprocessing import REQUIRED_FEATURE_COLUMNS
from ml.train import REQUIRED_TRAINING_COLUMNS, train_models


router = APIRouter()


def _ensure_initialized(request: Request) -> None:
    if not getattr(request.app.state, "_initialized", False):
        from app.main import initialize_app_state

        initialize_app_state(request.app)


def get_predictor(request: Request):
    _ensure_initialized(request)
    return request.app.state.predictor


def get_analytics(request: Request):
    _ensure_initialized(request)
    return request.app.state.analytics


def get_history(request: Request):
    _ensure_initialized(request)
    return request.app.state.history


def get_settings_dep(request: Request):
    _ensure_initialized(request)
    return request.app.state.settings


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(
    predictor=Depends(get_predictor),
    analytics=Depends(get_analytics),
    settings=Depends(get_settings_dep),
) -> HealthResponse:
    """Return service health, loaded model status, and dataset availability."""
    models_loaded = predictor.is_loaded
    dataset_available = analytics.is_available
    available_models = (
        ["Decision Tree Regressor", "AdaBoost Regressor"] if models_loaded else []
    )
    return HealthResponse(
        status="healthy" if (models_loaded and dataset_available) else "degraded",
        service=settings.app_name,
        version=settings.app_version,
        models_loaded=models_loaded,
        dataset_available=dataset_available,
        available_models=available_models,
        dataset_rows=analytics.get_row_count(),
    )


@router.get("/api/dashboard", tags=["Analytics"])
def get_dashboard(
    predictor=Depends(get_predictor),
    analytics=Depends(get_analytics),
) -> Dict[str, Any]:
    """Return aggregated BigMart KPIs, category/outlet breakdowns, and insights."""
    if not analytics.is_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="BigMart training dataset is not loaded on the backend.",
        )
    return analytics.get_dashboard_data(evaluation_report=predictor.evaluation_report)


@router.get("/api/model-metrics", tags=["Models"])
def get_model_metrics(predictor=Depends(get_predictor)) -> Dict[str, Any]:
    """Return validation and training metrics, hyperparameters, and residual diagnostics."""
    try:
        predictor.ensure_loaded()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    if not predictor.evaluation_report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model evaluation report not found.",
        )
    return predictor.evaluation_report


@router.get("/api/feature-importance", tags=["Models"])
def get_feature_importance(predictor=Depends(get_predictor)) -> Dict[str, Any]:
    """Return Decision Tree and AdaBoost feature importances."""
    try:
        predictor.ensure_loaded()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    importance = predictor.evaluation_report.get("feature_importance")
    if not importance:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Feature importance data is unavailable.",
        )
    return importance


@router.post("/api/predict", response_model=PredictionResponse, tags=["Predictions"])
def predict_single(
    payload: PredictionInput,
    predictor=Depends(get_predictor),
    history=Depends(get_history),
) -> PredictionResponse:
    """Predict BigMart item-outlet sales using both Decision Tree and AdaBoost models."""
    try:
        predictor.ensure_loaded()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    payload_dict = payload.model_dump()
    result = predictor.predict_single(payload_dict)

    saved = history.add_record(
        source="Single Prediction",
        item_type=payload.Item_Type,
        item_mrp=payload.Item_MRP,
        outlet_identifier=payload.Outlet_Identifier,
        outlet_type=payload.Outlet_Type,
        decision_tree_sales=result["decision_tree_sales"],
        adaboost_sales=result["adaboost_sales"],
        recommended_model=result["recommended_model"],
        input_payload=payload_dict,
    )

    return PredictionResponse(
        record_id=saved["id"],
        timestamp=saved["timestamp"],
        decision_tree_sales=result["decision_tree_sales"],
        adaboost_sales=result["adaboost_sales"],
        difference=result["difference"],
        percentage_difference=result["percentage_difference"],
        recommended_model=result["recommended_model"],
        recommended_sales=result["recommended_sales"],
        explanation=result["explanation"],
        input_summary=payload_dict,
    )


@router.post("/api/predict/bulk", response_model=BulkPredictionResponse, tags=["Predictions"])
async def predict_bulk(
    file: UploadFile = File(..., description="CSV file containing BigMart item and outlet records."),
    predictor=Depends(get_predictor),
    history=Depends(get_history),
) -> BulkPredictionResponse:
    """Validate an uploaded CSV file and generate bulk predictions with both models."""
    try:
        predictor.ensure_loaded()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file format. Please upload a .csv file.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded CSV file is empty.",
        )

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse CSV file: {exc}",
        ) from exc

    if df.empty:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded CSV contains headers but zero data rows.",
        )

    if len(df) > 10000:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 10,000 rows per bulk prediction request.",
        )

    missing_cols = [col for col in REQUIRED_FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Missing required columns: {', '.join(missing_cols)}",
        )

    # Validate numeric ranges on essential numeric columns
    for num_col in ["Item_MRP", "Item_Visibility", "Outlet_Establishment_Year"]:
        coerced = pd.to_numeric(df[num_col], errors="coerce")
        if coerced.isna().any():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Column '{num_col}' contains missing or non-numeric values.",
            )
    if (pd.to_numeric(df["Item_MRP"]) <= 0).any():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Column 'Item_MRP' must contain positive values (> 0).",
        )

    preds = predictor.predict_dataframe(df)
    dt_preds = np.round(preds["decision_tree"], 2)
    ab_preds = np.round(preds["adaboost"], 2)

    rec_model = predictor.recommended_model_name
    rec_preds = ab_preds if "AdaBoost" in rec_model else dt_preds

    output_df = df.copy()
    output_df["Decision_Tree_Predicted_Sales"] = dt_preds
    output_df["AdaBoost_Predicted_Sales"] = ab_preds
    output_df["Recommended_Predicted_Sales"] = rec_preds
    output_records = output_df.replace({np.nan: None}).to_dict(orient="records")

    summary = {
        "decision_tree_avg_sales": round(float(np.mean(dt_preds)), 2),
        "adaboost_avg_sales": round(float(np.mean(ab_preds)), 2),
        "recommended_avg_sales": round(float(np.mean(rec_preds)), 2),
        "recommended_total_sales": round(float(np.sum(rec_preds)), 2),
        "min_predicted_sales": round(float(np.min(rec_preds)), 2),
        "max_predicted_sales": round(float(np.max(rec_preds)), 2),
    }

    history.add_record(
        source=f"Bulk CSV ({file.filename}, {len(df)} rows)",
        item_type="Multiple",
        item_mrp=round(float(pd.to_numeric(df["Item_MRP"]).mean()), 2),
        outlet_identifier="Multiple",
        outlet_type="Multiple",
        decision_tree_sales=summary["decision_tree_avg_sales"],
        adaboost_sales=summary["adaboost_avg_sales"],
        recommended_model=rec_model,
        input_payload={"filename": file.filename, "rows": int(len(df))},
    )

    return BulkPredictionResponse(
        total_rows=int(len(df)),
        processed_rows=int(len(output_records)),
        recommended_model=rec_model,
        summary=summary,
        predictions=output_records,
    )


@router.get("/api/history", tags=["History"])
def get_prediction_history(
    limit: int = Query(default=100, ge=1, le=500),
    history=Depends(get_history),
) -> Dict[str, Any]:
    """Return recent prediction history records."""
    records = history.list_records(limit=limit)
    return {"count": len(records), "records": records}


@router.delete("/api/history", tags=["History"])
def clear_prediction_history(history=Depends(get_history)) -> Dict[str, Any]:
    """Clear stored prediction history records."""
    deleted = history.clear_records()
    return {"cleared": True, "deleted_count": deleted}


@router.get("/api/dataset/summary", tags=["Dataset"])
def get_dataset_summary(analytics=Depends(get_analytics)) -> Dict[str, Any]:
    """Return dataset schema, missing-value counts, duplicates, and statistical summary."""
    if not analytics.is_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="BigMart training dataset is not available.",
        )
    return analytics.get_dataset_summary()


@router.get("/api/dataset/records", tags=["Dataset"])
def query_dataset_records(
    item_type: Optional[str] = Query(default=None),
    outlet_type: Optional[str] = Query(default=None),
    outlet_location_type: Optional[str] = Query(default=None),
    outlet_size: Optional[str] = Query(default=None),
    outlet_identifier: Optional[str] = Query(default=None),
    mrp_min: Optional[float] = Query(default=None, ge=0),
    mrp_max: Optional[float] = Query(default=None, ge=0),
    limit: int = Query(default=150, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    analytics=Depends(get_analytics),
) -> Dict[str, Any]:
    """Return filtered dataset preview records and distribution arrays."""
    if not analytics.is_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="BigMart training dataset is not available.",
        )
    return analytics.query_records(
        item_type=item_type,
        outlet_type=outlet_type,
        outlet_location_type=outlet_location_type,
        outlet_size=outlet_size,
        outlet_identifier=outlet_identifier,
        mrp_min=mrp_min,
        mrp_max=mrp_max,
        limit=limit,
        offset=offset,
    )


@router.get("/api/dataset/sample-bulk-csv", tags=["Dataset"])
def get_sample_bulk_csv(settings=Depends(get_settings_dep)) -> Dict[str, Any]:
    """Return sample unlabeled rows from Test.csv (if present) for bulk prediction demos."""
    test_path: Path = settings.dataset_path.parent / "Test.csv"
    source_path = test_path if test_path.exists() else settings.dataset_path
    if not source_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sample CSV source dataset not found.",
        )
    df = pd.read_csv(source_path).head(20)
    if "Item_Outlet_Sales" in df.columns:
        df = df.drop(columns=["Item_Outlet_Sales"])
    return {
        "filename": "bigmart_sample_bulk.csv",
        "rows": int(len(df)),
        "csv_content": df.to_csv(index=False),
    }


@router.post("/api/dataset/upload-and-train", tags=["Dataset"])
async def upload_training_dataset(
    file: UploadFile = File(..., description="Labeled BigMart training CSV containing Item_Outlet_Sales."),
    predictor=Depends(get_predictor),
    analytics=Depends(get_analytics),
    settings=Depends(get_settings_dep),
) -> Dict[str, Any]:
    """Allow uploading a labeled BigMart CSV dataset and retraining the models."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file format. Please upload a .csv file.",
        )
    raw_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unable to read CSV: {exc}",
        ) from exc

    missing = sorted(REQUIRED_TRAINING_COLUMNS - set(df.columns))
    if missing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Uploaded dataset is missing required supervised columns: {', '.join(missing)}. "
                "Do not upload Test.csv as training data."
            ),
        )

    target_dataset_path = settings.dataset_path
    target_model_dir = settings.model_dir
    if os.getenv("VERCEL") or not os.access(target_dataset_path.parent, os.W_OK):
        target_dataset_path = Path("/tmp/bigmart_data/Train.csv")
        target_model_dir = Path("/tmp/bigmart_models")

    target_dataset_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target_dataset_path, index=False)
    analytics.dataset_path = target_dataset_path
    analytics.invalidate_cache()
    report = train_models(dataset_path=target_dataset_path, model_dir=target_model_dir)
    predictor.model_dir = target_model_dir
    predictor.load()
    return {
        "status": "retrained",
        "rows": int(len(df)),
        "better_model": report["better_model"],
        "models": report["models"],
    }
