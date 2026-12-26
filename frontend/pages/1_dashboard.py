"""Dashboard page — KPIs, distributions, outlet/category analysis, and insights."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.ui import (
    render_hero,
    render_insight_card,
    render_kpi_card,
    show_backend_error,
    style_plotly_figure,
)
from services.api_client import BackendAPIError, BigMartAPIClient


render_hero(
    badge="Executive Analytics Overview",
    title="BigMart Sales Intelligence Dashboard",
    subtitle=(
        "Explore store-level sales dynamics, item category performance, pricing trends, "
        "and data-driven insights powered by the FastAPI analytics engine."
    ),
)

client = BigMartAPIClient()

try:
    with st.spinner("Loading live BigMart analytics from FastAPI backend..."):
        data = client.get_dashboard()
except BackendAPIError as exc:
    show_backend_error(exc)
    st.stop()

kpis = data["kpis"]

# Top KPI Cards
col1, col2, col3, col4 = st.columns(4)
with col1:
    render_kpi_card(
        "Total Dataset Records",
        f"{kpis['total_records']:,}",
        "10 BigMart Stores • 16 Categories",
    )
with col2:
    render_kpi_card(
        "Average Item-Outlet Sales",
        f"{kpis['average_sales']:,.2f}",
        f"Median: {kpis['median_sales']:,.2f}",
    )
with col3:
    render_kpi_card(
        "Average Item MRP",
        f"{kpis['average_mrp']:,.2f}",
        f"MRP–Sales Correlation r = {kpis['mrp_sales_correlation']:.3f}",
    )
with col4:
    render_kpi_card(
        "Best-Performing Outlet",
        f"{kpis['best_outlet_identifier']}",
        f"{kpis['best_outlet_type']} • Avg {kpis['best_outlet_avg_sales']:,.2f}",
    )

st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

# Row 1 Charts: Sales Distribution & Outlet Performance
c_left, c_right = st.columns(2)

with c_left:
    hist_df = pd.DataFrame(data["sales_distribution"])
    fig_hist = px.bar(
        hist_df,
        x="bin_label",
        y="count",
        title="Distribution of Item Outlet Sales",
        labels={"bin_label": "Sales Range", "count": "Record Count"},
        color_discrete_sequence=["#14B8A6"],
    )
    fig_hist.update_layout(xaxis_tickangle=-45)
    style_plotly_figure(fig_hist, height=400)
    st.plotly_chart(fig_hist, use_container_width=True)

with c_right:
    outlet_df = pd.DataFrame(data["outlet_analysis"])
    fig_outlet = px.bar(
        outlet_df,
        x="Outlet_Identifier",
        y="avg_sales",
        color="Outlet_Type",
        title="Average Sales by Outlet Identifier & Store Format",
        labels={"Outlet_Identifier": "Outlet", "avg_sales": "Average Sales", "Outlet_Type": "Outlet Type"},
        hover_data=["Outlet_Location_Type", "record_count", "total_sales"],
        color_discrete_sequence=["#14B8A6", "#3B82F6", "#38BDF8", "#F59E0B"],
    )
    style_plotly_figure(fig_outlet, height=400)
    st.plotly_chart(fig_outlet, use_container_width=True)

# Row 2 Charts: Item Category Analysis & MRP vs Sales
c_left2, c_right2 = st.columns(2)

with c_left2:
    item_df = pd.DataFrame(data["item_type_analysis"]).sort_values("avg_sales", ascending=True)
    fig_item = px.bar(
        item_df,
        x="avg_sales",
        y="Item_Type",
        orientation="h",
        color="avg_mrp",
        title="Item Type Performance (Average Sales & Mean MRP)",
        labels={"avg_sales": "Average Sales", "Item_Type": "Item Category", "avg_mrp": "Avg MRP"},
        hover_data=["record_count", "total_sales"],
        color_continuous_scale="Tealgrn",
    )
    style_plotly_figure(fig_item, height=460)
    st.plotly_chart(fig_item, use_container_width=True)

with c_right2:
    scatter_df = pd.DataFrame(data["mrp_scatter_sample"])
    fig_mrp = px.scatter(
        scatter_df,
        x="Item_MRP",
        y="Item_Outlet_Sales",
        color="Outlet_Type",
        opacity=0.68,
        title="Item MRP vs. Item Outlet Sales (Sampled Records)",
        labels={"Item_MRP": "Item MRP", "Item_Outlet_Sales": "Outlet Sales"},
        color_discrete_sequence=["#14B8A6", "#3B82F6", "#38BDF8", "#F59E0B"],
    )
    style_plotly_figure(fig_mrp, height=460)
    st.plotly_chart(fig_mrp, use_container_width=True)

# Row 3: Outlet Type Summary & MRP Band Breakdown
c_left3, c_right3 = st.columns(2)

with c_left3:
    otype_df = pd.DataFrame(data["outlet_type_analysis"])
    fig_otype = px.bar(
        otype_df,
        x="Outlet_Type",
        y=["avg_sales", "median_sales"],
        barmode="group",
        title="Mean vs. Median Sales by Outlet Type",
        labels={"value": "Sales", "variable": "Metric", "Outlet_Type": "Outlet Type"},
        color_discrete_sequence=["#3B82F6", "#14B8A6"],
    )
    style_plotly_figure(fig_otype, height=360)
    st.plotly_chart(fig_otype, use_container_width=True)

with c_right3:
    band_df = pd.DataFrame(data["mrp_band_analysis"])
    fig_band = px.bar(
        band_df,
        x="mrp_band",
        y="avg_sales",
        text="record_count",
        title="Average Sales Across MRP Price Tiers",
        labels={"mrp_band": "MRP Tier", "avg_sales": "Average Sales"},
        color_discrete_sequence=["#38BDF8"],
    )
    fig_band.update_traces(texttemplate="%{text} items", textposition="outside")
    style_plotly_figure(fig_band, height=360)
    st.plotly_chart(fig_band, use_container_width=True)

# Key Business Insights
st.markdown("### Key Business Insights (Computed from Dataset & Models)")
insights = data.get("business_insights", [])
ins_cols = st.columns(2)
for idx, insight in enumerate(insights):
    with ins_cols[idx % 2]:
        render_insight_card(insight["title"], insight["detail"])
