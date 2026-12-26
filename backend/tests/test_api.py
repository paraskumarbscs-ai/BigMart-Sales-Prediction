"""Automated test suite for BigMart Sales Prediction FastAPI backend and ML pipeline."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import create_app


MODEL_DIR = BACKEND_DIR / "ml" / "models"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create TestClient with isolated history DB and loaded models."""
    app = create_app()
    with TestClient(app) as test_client:
        # Redirect history DB to tmp_path so tests do not mutate real history
        from app.services.history import PredictionHistoryService

        app.state.history = PredictionHistoryService(db_path=tmp_path / "test_history.db")
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["models_loaded"] is True
    assert data["dataset_available"] is True
    assert data["dataset_rows"] == 8523
    assert set(data["available_models"]) == {
        "Decision Tree Regressor",
        "AdaBoost Regressor",
    }


def test_dashboard_endpoint(client: TestClient) -> None:
    response = client.get("/api/dashboard")
    assert response.status_code == 200
    data = response.json()
    assert data["kpis"]["total_records"] == 8523
    assert data["kpis"]["average_sales"] > 0
    assert data["kpis"]["average_mrp"] > 0
    assert len(data["outlet_analysis"]) == 10
    assert len(data["item_type_analysis"]) == 16
    assert len(data["business_insights"]) >= 3


def test_model_metrics_and_feature_importance(client: TestClient) -> None:
    metrics_resp = client.get("/api/model-metrics")
    assert metrics_resp.status_code == 200
    metrics_data = metrics_resp.json()
    for key in ("decision_tree", "adaboost"):
        val_metrics = metrics_data["models"][key]["validation_metrics"]
        assert set(val_metrics.keys()) == {"mae", "mse", "rmse", "r2"}
        assert val_metrics["rmse"] > 0
        assert 0.0 < val_metrics["r2"] < 1.0

    fi_resp = client.get("/api/feature-importance")
    assert fi_resp.status_code == 200
    fi_data = fi_resp.json()
    assert len(fi_data["decision_tree"]["grouped_features"]) > 0
    assert len(fi_data["adaboost"]["grouped_features"]) > 0


def test_single_prediction_and_history_lifecycle(client: TestClient) -> None:
    payload = {
        "Item_Identifier": "FDA15",
        "Item_Weight": 9.3,
        "Item_Fat_Content": "Low Fat",
        "Item_Visibility": 0.016047,
        "Item_Type": "Dairy",
        "Item_MRP": 249.81,
        "Outlet_Identifier": "OUT049",
        "Outlet_Establishment_Year": 1999,
        "Outlet_Size": "Medium",
        "Outlet_Location_Type": "Tier 1",
        "Outlet_Type": "Supermarket Type1",
    }
    pred_resp = client.post("/api/predict", json=payload)
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert pred_data["decision_tree_sales"] > 0
    assert pred_data["adaboost_sales"] > 0
    assert pred_data["recommended_sales"] > 0

    history_resp = client.get("/api/history")
    assert history_resp.status_code == 200
    assert history_resp.json()["count"] == 1

    clear_resp = client.delete("/api/history")
    assert clear_resp.status_code == 200
    assert clear_resp.json()["cleared"] is True
    assert client.get("/api/history").json()["count"] == 0


def test_single_prediction_validation_rejects_invalid_inputs(client: TestClient) -> None:
    bad_payload = {
        "Item_Weight": -5.0,
        "Item_Fat_Content": "UltraFat",
        "Item_Visibility": 0.02,
        "Item_Type": "Dairy",
        "Item_MRP": -10.0,
        "Outlet_Identifier": "INVALID99",
        "Outlet_Establishment_Year": 1999,
        "Outlet_Size": "Medium",
        "Outlet_Location_Type": "Tier 1",
        "Outlet_Type": "Supermarket Type1",
    }
    response = client.post("/api/predict", json=bad_payload)
    assert response.status_code == 422


def test_bulk_prediction_valid_and_invalid_csv(client: TestClient) -> None:
    csv_content = (
        "Item_Identifier,Item_Weight,Item_Fat_Content,Item_Visibility,Item_Type,"
        "Item_MRP,Outlet_Identifier,Outlet_Establishment_Year,Outlet_Size,"
        "Outlet_Location_Type,Outlet_Type\n"
        "FDA15,9.3,Low Fat,0.016,Dairy,249.8,OUT049,1999,Medium,Tier 1,Supermarket Type1\n"
        "DRC01,5.92,Regular,0.019,Soft Drinks,48.3,OUT018,2009,Medium,Tier 3,Supermarket Type2\n"
    )
    resp = client.post(
        "/api/predict/bulk",
        files={"file": ("sample.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["processed_rows"] == 2
    assert len(data["predictions"]) == 2
    assert "Decision_Tree_Predicted_Sales" in data["predictions"][0]
    assert "AdaBoost_Predicted_Sales" in data["predictions"][0]

    # Missing required column
    bad_csv = "Item_Weight,Item_MRP\n9.3,249.8\n"
    bad_resp = client.post(
        "/api/predict/bulk",
        files={"file": ("bad.csv", io.BytesIO(bad_csv.encode("utf-8")), "text/csv")},
    )
    assert bad_resp.status_code == 400


def test_dataset_explorer_endpoints(client: TestClient) -> None:
    summary = client.get("/api/dataset/summary")
    assert summary.status_code == 200
    assert summary.json()["rows"] == 8523
    assert summary.json()["columns"] == 12

    records = client.get("/api/dataset/records", params={"outlet_type": "Grocery Store", "limit": 25})
    assert records.status_code == 200
    rec_data = records.json()
    assert rec_data["returned_rows"] == 25
    assert all(r["Outlet_Type"] == "Grocery Store" for r in rec_data["records"])


def test_saved_joblib_pipeline_consistency() -> None:
    preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")
    dt_model = joblib.load(MODEL_DIR / "decision_tree_model.joblib")
    ab_model = joblib.load(MODEL_DIR / "adaboost_model.joblib")

    sample = pd.DataFrame(
        [
            {
                "Item_Identifier": "FDX07",
                "Item_Weight": np.nan,
                "Item_Fat_Content": "reg",
                "Item_Visibility": 0.0,
                "Item_Type": "Fruits and Vegetables",
                "Item_MRP": 182.095,
                "Outlet_Identifier": "OUT010",
                "Outlet_Establishment_Year": 1998,
                "Outlet_Size": np.nan,
                "Outlet_Location_Type": "Tier 3",
                "Outlet_Type": "Grocery Store",
            }
        ]
    )
    transformed = preprocessor.transform(sample)
    assert not np.isnan(transformed).any()
    assert dt_model.predict(transformed)[0] > 0
    assert ab_model.predict(transformed)[0] > 0
