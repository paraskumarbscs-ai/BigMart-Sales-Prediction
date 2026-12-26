"""Bulk Sales Prediction page — Upload CSV, validate columns, predict, and download CSV."""

from __future__ import annotations

import io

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


REQUIRED_BULK_COLUMNS = [
    "Item_Weight",
    "Item_Fat_Content",
    "Item_Visibility",
    "Item_Type",
    "Item_MRP",
    "Outlet_Identifier",
    "Outlet_Establishment_Year",
    "Outlet_Size",
    "Outlet_Location_Type",
    "Outlet_Type",
]

render_hero(
    badge="Batch CSV Forecasting",
    title="Bulk Sales Prediction",
    subtitle=(
        "Upload a multi-row BigMart CSV file, validate schema requirements automatically, "
        "predict sales with Decision Tree and AdaBoost, and download enriched CSV results."
    ),
)

client = BigMartAPIClient()

with st.expander("Required CSV Schema & Sample Template", expanded=False):
    st.markdown(
        "Your CSV must include these columns (`Item_Identifier` is optional): "
        + ", ".join(f"`{c}`" for c in REQUIRED_BULK_COLUMNS)
    )
    if st.button("Load Sample BigMart CSV (20 unlabeled rows from Test.csv)"):
        try:
            sample = client.get_sample_bulk_csv()
            st.session_state["sample_bulk_csv"] = sample["csv_content"]
        except BackendAPIError as exc:
            show_backend_error(exc)

    if "sample_bulk_csv" in st.session_state:
        st.download_button(
            label="Download Sample Bulk Input CSV",
            data=st.session_state["sample_bulk_csv"],
            file_name="bigmart_sample_bulk.csv",
            mime="text/csv",
        )

uploaded_file = st.file_uploader(
    "Upload CSV for Bulk Sales Prediction",
    type=["csv"],
    help="Maximum 10,000 rows per upload.",
)

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    try:
        preview_df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        st.error(f"Could not read uploaded CSV: {exc}")
        st.stop()

    missing_cols = [col for col in REQUIRED_BULK_COLUMNS if col not in preview_df.columns]
    st.markdown(f"**Uploaded File:** `{uploaded_file.name}` ({len(preview_df):,} rows × {len(preview_df.columns)} columns)")

    if missing_cols:
        st.error(f"Missing required columns: {', '.join(missing_cols)}")
        render_dataframe(preview_df.head(10), use_container_width=True)
        st.stop()

    st.success("Column validation passed. Preview of first 10 rows:")
    render_dataframe(preview_df.head(10), use_container_width=True, hide_index=True)

    if st.button("Run Bulk Predictions", type="primary", use_container_width=True):
        try:
            with st.spinner("Processing bulk CSV through FastAPI ML engine..."):
                result = client.predict_bulk(uploaded_file.name, raw_bytes)
        except BackendAPIError as exc:
            show_backend_error(exc)
            st.stop()

        st.session_state["bulk_result"] = result
        summary = result["summary"]

        history_list = st.session_state.setdefault("session_history", [])
        history_list.insert(
            0,
            {
                "id": f"bulk-{len(history_list) + 1}",
                "timestamp": pd.Timestamp.utcnow().isoformat(),
                "source": f"Bulk CSV ({uploaded_file.name}, {result['processed_rows']} rows)",
                "item_type": "Multiple",
                "item_mrp": round(float(pd.to_numeric(preview_df["Item_MRP"], errors="coerce").mean()), 2),
                "outlet_identifier": "Multiple",
                "outlet_type": "Multiple",
                "decision_tree_sales": summary["decision_tree_avg_sales"],
                "adaboost_sales": summary["adaboost_avg_sales"],
                "recommended_model": result["recommended_model"],
            },
        )

if "bulk_result" in st.session_state:
    res = st.session_state["bulk_result"]
    summary = res["summary"]
    out_df = pd.DataFrame(res["predictions"])

    st.success(f"Generated predictions for **{res['processed_rows']:,}** rows using both models.")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Rows Predicted", f"{res['processed_rows']:,}", res["recommended_model"])
    with k2:
        render_kpi_card("Decision Tree Avg", f"{summary['decision_tree_avg_sales']:,.2f}", "Mean row prediction")
    with k3:
        render_kpi_card("AdaBoost Avg", f"{summary['adaboost_avg_sales']:,.2f}", "Mean row prediction")
    with k4:
        render_kpi_card("Total Forecast Revenue", f"{summary['recommended_total_sales']:,.2f}", "Recommended model sum")

    fig_dist = px.histogram(
        out_df,
        x=["Decision_Tree_Predicted_Sales", "AdaBoost_Predicted_Sales"],
        barmode="overlay",
        nbins=30,
        title="Distribution of Bulk Predicted Sales",
        labels={"value": "Predicted Sales", "variable": "Model"},
        color_discrete_sequence=["#3B82F6", "#14B8A6"],
    )
    style_plotly_figure(fig_dist, height=350)
    st.plotly_chart(fig_dist, use_container_width=True)

    st.markdown("#### Prediction Output Table")
    render_dataframe(out_df, use_container_width=True, hide_index=True)

    csv_output = out_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Predicted Results CSV",
        data=csv_output,
        file_name="bigmart_bulk_predictions.csv",
        mime="text/csv",
        type="primary",
    )
