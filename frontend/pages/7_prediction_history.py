"""Prediction History page — Session & API history viewer with clear action."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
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
    badge="Audit & Session Log",
    title="Prediction History",
    subtitle=(
        "Review recent single and bulk sales forecasts generated during your session "
        "and inspect backend-persisted prediction logs."
    ),
)

client = BigMartAPIClient()

col_act1, col_act2 = st.columns([3, 1])
with col_act2:
    if st.button("Clear History", type="secondary", use_container_width=True):
        st.session_state["session_history"] = []
        try:
            client.clear_history()
            st.success("Prediction history cleared.")
        except BackendAPIError as exc:
            show_backend_error(exc)
        st.rerun()

backend_records = []
try:
    hist_resp = client.get_history(limit=100)
    backend_records = hist_resp.get("records", [])
except BackendAPIError as exc:
    show_backend_error(exc)

session_records = st.session_state.get("session_history", [])

# Merge backend SQLite records and session records cleanly by unique id
seen_ids = set()
combined_records = []
for rec in session_records + backend_records:
    rec_key = (rec.get("id"), rec.get("timestamp"))
    if rec_key not in seen_ids:
        seen_ids.add(rec_key)
        combined_records.append(rec)

if not combined_records:
    st.info(
        "No predictions recorded yet. Run a forecast on the **Sales Prediction** or "
        "**Bulk Prediction** page to populate history."
    )
    st.stop()

df_hist = pd.DataFrame(combined_records)
display_cols = [
    c
    for c in [
        "id",
        "timestamp",
        "source",
        "item_type",
        "item_mrp",
        "outlet_identifier",
        "outlet_type",
        "decision_tree_sales",
        "adaboost_sales",
        "recommended_model",
    ]
    if c in df_hist.columns
]

k1, k2, k3 = st.columns(3)
with k1:
    render_kpi_card("Logged Forecasts", f"{len(df_hist):,}", "Session + Backend Log")
with k2:
    render_kpi_card(
        "Avg Decision Tree Sales",
        f"{df_hist['decision_tree_sales'].mean():,.2f}",
        "Across logged requests",
    )
with k3:
    render_kpi_card(
        "Avg AdaBoost Sales",
        f"{df_hist['adaboost_sales'].mean():,.2f}",
        "Across logged requests",
    )

st.markdown("### Recorded Predictions")
render_dataframe(df_hist[display_cols], use_container_width=True, hide_index=True)

if len(df_hist) >= 1:
    chart_df = df_hist.head(20).iloc[::-1].reset_index(drop=True)
    chart_df["Run"] = [f"#{i + 1} ({row['outlet_identifier']})" for i, row in chart_df.iterrows()]
    fig = px.line(
        chart_df,
        x="Run",
        y=["decision_tree_sales", "adaboost_sales"],
        markers=True,
        title="Recent Forecast Trajectory (Decision Tree vs. AdaBoost)",
        labels={"value": "Predicted Sales", "variable": "Model"},
        color_discrete_sequence=["#3B82F6", "#14B8A6"],
    )
    style_plotly_figure(fig, height=340)
    st.plotly_chart(fig, use_container_width=True)

st.download_button(
    label="Export History as CSV",
    data=df_hist[display_cols].to_csv(index=False).encode("utf-8"),
    file_name="bigmart_prediction_history.csv",
    mime="text/csv",
)
