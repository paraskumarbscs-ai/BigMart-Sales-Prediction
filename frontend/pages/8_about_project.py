"""About Project page — Architecture, Kaggle dataset lineage, ML methodology, and API docs."""

from __future__ import annotations

import streamlit as st

from components.ui import render_hero, render_insight_card, show_backend_error
from services.api_client import BackendAPIError, BigMartAPIClient, get_backend_url


render_hero(
    badge="Documentation & Architecture",
    title="About BigMart Sales Prediction",
    subtitle=(
        "Production-grade retail forecasting platform combining Streamlit, FastAPI, "
        "Scikit-Learn Pipelines, Decision Tree Regression, and AdaBoost Regression."
    ),
)

c1, c2 = st.columns(2)
with c1:
    render_insight_card(
        "Decoupled Full-Stack Architecture",
        (
            "The Streamlit frontend communicates exclusively with the FastAPI REST API over JSON/HTTP. "
            "All preprocessing, feature engineering, model inference, and dataset analytics run inside "
            "the FastAPI backend without directly importing ML modules into the UI."
        ),
    )
    render_insight_card(
        "Dataset & Preprocessing Pipeline",
        (
            "Built on the 8,523-row BigMart Sales dataset (Kaggle: brijbhushannanda1979/bigmart-sales-data) "
            "and informed by the feature engineering workflow in hiralmshah/bigmart-sales-prediction: "
            "normalizing Item_Fat_Content, mapping Item_Category (Food, Drinks, Non-Consumable), "
            "computing Outlet_Years, imputing missing Item_Weight/Outlet_Size and zero Item_Visibility "
            "strictly inside the training-fitted scikit-learn pipeline to avoid data leakage."
        ),
    )

with c2:
    render_insight_card(
        "Decision Tree & AdaBoost Regression",
        (
            "Both DecisionTreeRegressor and AdaBoostRegressor (with tuned DecisionTree base learners) "
            "are tuned via 5-fold cross-validation and evaluated on a held-out 20% validation set "
            "using MAE, MSE, RMSE, and R² Score. Fitted artifacts are persisted with Joblib."
        ),
    )
    render_insight_card(
        "Interactive API Documentation",
        (
            f"FastAPI serves OpenAPI / Swagger interactive documentation at `{get_backend_url()}/docs` "
            "for endpoints `/health`, `/api/dashboard`, `/api/model-metrics`, `/api/predict`, "
            "`/api/predict/bulk`, `/api/feature-importance`, `/api/dataset/*`, and `/api/history`."
        ),
    )

st.markdown("### Live Backend Diagnostics")
client = BigMartAPIClient()
try:
    health = client.health()
    st.json(health)
except BackendAPIError as exc:
    show_backend_error(exc)
