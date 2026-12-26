"""Model Comparison page — Real MAE, MSE, RMSE, R2, actual vs predicted, and residuals."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.ui import (
    render_dataframe,
    render_hero,
    render_kpi_card,
    show_backend_error,
    style_plotly_figure,
)
from services.api_client import BackendAPIError, BigMartAPIClient


render_hero(
    badge="Validation Evaluation",
    title="Decision Tree vs. AdaBoost Model Comparison",
    subtitle=(
        "Compare out-of-sample regression performance using actual validation metrics, "
        "tuned hyperparameters, parity plots, and residual diagnostics."
    ),
)

client = BigMartAPIClient()

try:
    with st.spinner("Loading evaluation metrics from FastAPI backend..."):
        report = client.get_model_metrics()
except BackendAPIError as exc:
    show_backend_error(exc)
    st.stop()

dt_info = report["models"]["decision_tree"]
ab_info = report["models"]["adaboost"]
dt_val = dt_info["validation_metrics"]
ab_val = ab_info["validation_metrics"]
dataset_meta = report["dataset"]

st.success(f"**Better-Performing Model:** {report['better_model']} — {report['comparison_summary']}")

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card(
        "Decision Tree RMSE",
        f"{dt_val['rmse']:,.2f}",
        f"R² = {dt_val['r2']:.4f} • MAE = {dt_val['mae']:,.2f}",
    )
with c2:
    render_kpi_card(
        "AdaBoost RMSE",
        f"{ab_val['rmse']:,.2f}",
        f"R² = {ab_val['r2']:.4f} • MAE = {ab_val['mae']:,.2f}",
    )
with c3:
    render_kpi_card(
        "Validation Split",
        f"{dataset_meta['validation_rows']:,} rows",
        f"Train: {dataset_meta['train_rows']:,} • Features: {dataset_meta['encoded_feature_count']}",
    )
with c4:
    rmse_diff = abs(dt_val["rmse"] - ab_val["rmse"])
    render_kpi_card(
        "RMSE Spread",
        f"{rmse_diff:,.2f}",
        f"Winner: {report['better_model'].split()[0]}",
    )

st.markdown("### Validation & Training Metrics Table")
metrics_df = pd.DataFrame(
    [
        {
            "Model": "Decision Tree Regressor",
            "Split": "Validation (20%)",
            "MAE": dt_val["mae"],
            "MSE": dt_val["mse"],
            "RMSE": dt_val["rmse"],
            "R² Score": dt_val["r2"],
        },
        {
            "Model": "AdaBoost Regressor",
            "Split": "Validation (20%)",
            "MAE": ab_val["mae"],
            "MSE": ab_val["mse"],
            "RMSE": ab_val["rmse"],
            "R² Score": ab_val["r2"],
        },
        {
            "Model": "Decision Tree Regressor",
            "Split": "Training (80%)",
            "MAE": dt_info["train_metrics"]["mae"],
            "MSE": dt_info["train_metrics"]["mse"],
            "RMSE": dt_info["train_metrics"]["rmse"],
            "R² Score": dt_info["train_metrics"]["r2"],
        },
        {
            "Model": "AdaBoost Regressor",
            "Split": "Training (80%)",
            "MAE": ab_info["train_metrics"]["mae"],
            "MSE": ab_info["train_metrics"]["mse"],
            "RMSE": ab_info["train_metrics"]["rmse"],
            "R² Score": ab_info["train_metrics"]["r2"],
        },
    ]
)
render_dataframe(metrics_df, use_container_width=True, hide_index=True)

# Metric comparison bar charts
col_m1, col_m2 = st.columns(2)
with col_m1:
    err_df = pd.DataFrame(
        [
            {"Metric": "MAE", "Decision Tree": dt_val["mae"], "AdaBoost": ab_val["mae"]},
            {"Metric": "RMSE", "Decision Tree": dt_val["rmse"], "AdaBoost": ab_val["rmse"]},
        ]
    )
    fig_err = px.bar(
        err_df,
        x="Metric",
        y=["Decision Tree", "AdaBoost"],
        barmode="group",
        title="Validation Error Comparison (Lower is Better)",
        labels={"value": "Error (Sales Units)", "variable": "Model"},
        color_discrete_sequence=["#3B82F6", "#14B8A6"],
    )
    style_plotly_figure(fig_err, height=360)
    st.plotly_chart(fig_err, use_container_width=True)

with col_m2:
    r2_df = pd.DataFrame(
        [
            {"Model": "Decision Tree (Train)", "R2": dt_info["train_metrics"]["r2"]},
            {"Model": "Decision Tree (Validation)", "R2": dt_val["r2"]},
            {"Model": "AdaBoost (Train)", "R2": ab_info["train_metrics"]["r2"]},
            {"Model": "AdaBoost (Validation)", "R2": ab_val["r2"]},
        ]
    )
    fig_r2 = px.bar(
        r2_df,
        x="Model",
        y="R2",
        text="R2",
        title="R² Score Comparison (Higher is Better)",
        color="Model",
        color_discrete_sequence=["#60A5FA", "#2563EB", "#5EEAD4", "#0D9488"],
    )
    fig_r2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig_r2.update_layout(showlegend=False, yaxis_range=[0, min(1.0, max(r2_df["R2"]) * 1.25)])
    style_plotly_figure(fig_r2, height=360)
    st.plotly_chart(fig_r2, use_container_width=True)

# Tuned Hyperparameters
with st.expander("Tuned Hyperparameters (Cross-Validation)", expanded=False):
    hp1, hp2 = st.columns(2)
    with hp1:
        st.markdown("**Decision Tree Regressor**")
        st.json(dt_info["best_params"])
    with hp2:
        st.markdown("**AdaBoost Regressor**")
        st.json(ab_info["best_params"])

# Actual vs Predicted & Residual Analysis
diag = report["validation_diagnostics"]
pts_df = pd.DataFrame(diag["points"])
max_axis = float(max(pts_df["actual"].max(), pts_df["decision_tree_pred"].max(), pts_df["adaboost_pred"].max()))

st.markdown("### Actual vs. Predicted Sales (Validation Set)")
col_p1, col_p2 = st.columns(2)

with col_p1:
    fig_dt_p = px.scatter(
        pts_df,
        x="actual",
        y="decision_tree_pred",
        opacity=0.55,
        title="Decision Tree: Actual vs. Predicted",
        labels={"actual": "Actual Sales", "decision_tree_pred": "Predicted Sales"},
        color_discrete_sequence=["#3B82F6"],
    )
    fig_dt_p.add_trace(
        go.Scatter(x=[0, max_axis], y=[0, max_axis], mode="lines", name="Ideal Fit (y=x)", line=dict(color="#F59E0B", dash="dash"))
    )
    style_plotly_figure(fig_dt_p, height=380)
    st.plotly_chart(fig_dt_p, use_container_width=True)

with col_p2:
    fig_ab_p = px.scatter(
        pts_df,
        x="actual",
        y="adaboost_pred",
        opacity=0.55,
        title="AdaBoost: Actual vs. Predicted",
        labels={"actual": "Actual Sales", "adaboost_pred": "Predicted Sales"},
        color_discrete_sequence=["#14B8A6"],
    )
    fig_ab_p.add_trace(
        go.Scatter(x=[0, max_axis], y=[0, max_axis], mode="lines", name="Ideal Fit (y=x)", line=dict(color="#F59E0B", dash="dash"))
    )
    style_plotly_figure(fig_ab_p, height=380)
    st.plotly_chart(fig_ab_p, use_container_width=True)

st.markdown("### Residual Analysis (Actual − Predicted)")
col_r1, col_r2 = st.columns(2)

with col_r1:
    fig_res_hist = go.Figure()
    fig_res_hist.add_trace(
        go.Histogram(
            x=pts_df["decision_tree_residual"],
            name="Decision Tree Residuals",
            opacity=0.65,
            marker_color="#3B82F6",
        )
    )
    fig_res_hist.add_trace(
        go.Histogram(
            x=pts_df["adaboost_residual"],
            name="AdaBoost Residuals",
            opacity=0.65,
            marker_color="#14B8A6",
        )
    )
    fig_res_hist.update_layout(
        barmode="overlay",
        title="Residual Error Distribution",
        xaxis_title="Residual (Actual - Predicted)",
        yaxis_title="Count",
    )
    style_plotly_figure(fig_res_hist, height=380)
    st.plotly_chart(fig_res_hist, use_container_width=True)

with col_r2:
    fig_res_scatter = go.Figure()
    fig_res_scatter.add_trace(
        go.Scatter(
            x=pts_df["decision_tree_pred"],
            y=pts_df["decision_tree_residual"],
            mode="markers",
            name="Decision Tree",
            marker=dict(color="#3B82F6", opacity=0.45, size=6),
        )
    )
    fig_res_scatter.add_trace(
        go.Scatter(
            x=pts_df["adaboost_pred"],
            y=pts_df["adaboost_residual"],
            mode="markers",
            name="AdaBoost",
            marker=dict(color="#14B8A6", opacity=0.45, size=6),
        )
    )
    fig_res_scatter.add_hline(y=0, line_dash="dash", line_color="#F59E0B")
    fig_res_scatter.update_layout(
        title="Residuals vs. Predicted Values",
        xaxis_title="Predicted Sales",
        yaxis_title="Residual",
    )
    style_plotly_figure(fig_res_scatter, height=380)
    st.plotly_chart(fig_res_scatter, use_container_width=True)
