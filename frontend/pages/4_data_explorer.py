"""Data Explorer page — Schema, missingness, duplicates, interactive filters, and distributions."""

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
    badge="Exploratory Data Analysis",
    title="BigMart Dataset Explorer",
    subtitle=(
        "Inspect dataset dimensions, column types, missing-value profiles, duplicates, "
        "interactive subset filters, and live feature distributions."
    ),
)

client = BigMartAPIClient()

try:
    with st.spinner("Loading dataset profile from FastAPI backend..."):
        summary = client.get_dataset_summary()
except BackendAPIError as exc:
    show_backend_error(exc)
    st.stop()

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Dataset Dimensions", f"{summary['rows']:,} × {summary['columns']}", "Rows × Columns")
with k2:
    render_kpi_card("Total Missing Cells", f"{summary['total_missing_cells']:,}", "Item_Weight & Outlet_Size")
with k3:
    render_kpi_card("Duplicate Records", f"{summary['duplicate_rows']:,}", "Exact row duplicates")
with k4:
    render_kpi_card("Zero Visibility Rows", f"{summary['zero_visibility_count']:,}", "Imputed during preprocessing")

tab_profile, tab_filter, tab_upload = st.tabs(
    ["Schema & Missing Values", "Interactive Filter & Distributions", "Dataset Upload & Retrain"]
)

with tab_profile:
    col_info_df = pd.DataFrame(summary["columns_info"])
    c_left, c_right = st.columns([1.2, 1])

    with c_left:
        st.markdown("#### Column Information & Missingness")
        render_dataframe(col_info_df, use_container_width=True, hide_index=True)

    with c_right:
        missing_df = col_info_df[col_info_df["missing_count"] > 0]
        if not missing_df.empty:
            fig_miss = px.bar(
                missing_df,
                x="column",
                y="missing_pct",
                text="missing_count",
                title="Missing Values by Column (%)",
                labels={"column": "Column", "missing_pct": "Missing (%)"},
                color_discrete_sequence=["#F59E0B"],
            )
            fig_miss.update_traces(texttemplate="%{text} rows", textposition="outside")
            style_plotly_figure(fig_miss, height=340)
            st.plotly_chart(fig_miss, use_container_width=True)
        else:
            st.info("No missing values detected in the current dataset.")

    st.markdown("#### Numerical Summary Statistics")
    render_dataframe(pd.DataFrame(summary["numeric_summary"]), use_container_width=True, hide_index=True)

with tab_filter:
    opts = summary["filter_options"]
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        f_item = st.selectbox("Item Type", ["All"] + opts["Item_Type"])
    with f2:
        f_otype = st.selectbox("Outlet Type", ["All"] + opts["Outlet_Type"])
    with f3:
        f_loc = st.selectbox("Outlet Location", ["All"] + opts["Outlet_Location_Type"])
    with f4:
        f_size = st.selectbox("Outlet Size", ["All"] + opts["Outlet_Size"] + ["Missing"])

    mrp_stats = next(
        (item for item in summary["numeric_summary"] if item["column"] == "Item_MRP"),
        {"min": 0.0, "max": 300.0},
    )
    mrp_floor = float(int(mrp_stats["min"]))
    mrp_ceil = float(int(mrp_stats["max"]) + 1)
    mrp_range = st.slider(
        "Item MRP Range",
        min_value=mrp_floor,
        max_value=mrp_ceil,
        value=(mrp_floor, mrp_ceil),
    )

    query_params = {
        "item_type": f_item,
        "outlet_type": f_otype,
        "outlet_location_type": f_loc,
        "outlet_size": f_size,
        "mrp_min": mrp_range[0],
        "mrp_max": mrp_range[1],
        "limit": 200,
    }

    try:
        rec_resp = client.get_dataset_records(query_params)
    except BackendAPIError as exc:
        show_backend_error(exc)
        st.stop()

    st.markdown(
        f"Showing **{rec_resp['returned_rows']}** preview records out of "
        f"**{rec_resp['total_filtered_rows']:,}** matching rows."
    )
    if rec_resp["records"]:
        render_dataframe(pd.DataFrame(rec_resp["records"]), use_container_width=True, hide_index=True)

        dists = rec_resp["distributions"]
        d1, d2 = st.columns(2)
        with d1:
            num_choice = st.selectbox(
                "Numerical Feature Distribution",
                ["Item_Outlet_Sales", "Item_MRP", "Item_Weight", "Item_Visibility"],
            )
            fig_num = px.histogram(
                x=dists[num_choice],
                nbins=30,
                title=f"Filtered Distribution: {num_choice}",
                labels={"x": num_choice, "y": "Count"},
                color_discrete_sequence=["#14B8A6"],
            )
            style_plotly_figure(fig_num, height=360)
            st.plotly_chart(fig_num, use_container_width=True)

        with d2:
            cat_choice = st.selectbox(
                "Categorical Feature Distribution",
                ["Item_Type_counts", "Outlet_Type_counts"],
                format_func=lambda v: "Item Type" if v == "Item_Type_counts" else "Outlet Type",
            )
            cat_df = pd.DataFrame(dists[cat_choice])
            if not cat_df.empty:
                fig_cat = px.bar(
                    cat_df,
                    x="count",
                    y="category",
                    orientation="h",
                    title="Filtered Category Breakdown",
                    labels={"count": "Records", "category": "Category"},
                    color_discrete_sequence=["#3B82F6"],
                )
                style_plotly_figure(fig_cat, height=360)
                st.plotly_chart(fig_cat, use_container_width=True)
    else:
        st.warning("No rows match the selected filters.")

with tab_upload:
    st.markdown("#### Upload Labeled BigMart Training CSV & Retrain Models")
    st.caption(
        "Use this option if you want to refresh or replace the training dataset. "
        "The CSV must include the target column `Item_Outlet_Sales`."
    )
    uploaded_train = st.file_uploader("Upload Labeled Training CSV", type=["csv"], key="train_csv_uploader")
    if uploaded_train is not None:
        if st.button("Upload & Retrain Decision Tree + AdaBoost", type="primary"):
            try:
                with st.spinner("Uploading dataset and retraining both models (may take ~30–60s)..."):
                    retrain_res = client.upload_training_dataset(
                        uploaded_train.name, uploaded_train.getvalue()
                    )
                st.cache_data.clear()
                st.success(
                    f"Models retrained on {retrain_res['rows']:,} rows. "
                    f"Better model: {retrain_res['better_model']}."
                )
            except BackendAPIError as exc:
                show_backend_error(exc)
