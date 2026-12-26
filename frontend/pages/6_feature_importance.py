"""Feature Importance page — Predictive contribution analysis without causal overclaiming."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from components.ui import (
    render_dataframe,
    render_hero,
    render_insight_card,
    show_backend_error,
    style_plotly_figure,
)
from services.api_client import BackendAPIError, BigMartAPIClient


render_hero(
    badge="Model Interpretability",
    title="Feature Importance Analysis",
    subtitle=(
        "Inspect which product and outlet features contribute most to Decision Tree and "
        "AdaBoost regression predictions."
    ),
)

client = BigMartAPIClient()

try:
    with st.spinner("Fetching feature importances from FastAPI backend..."):
        fi_data = client.get_feature_importance()
except BackendAPIError as exc:
    show_backend_error(exc)
    st.stop()

st.warning(
    f"**Important Interpretation Note:** {fi_data.get('note', 'Feature importance reflects predictive association in tree splits, not causal impact.')}"
)

view_mode = st.radio(
    "Importance Granularity",
    ["Grouped Original Features", "Top Encoded Features"],
    horizontal=True,
)

dt_group = pd.DataFrame(fi_data["decision_tree"]["grouped_features"])
ab_group = pd.DataFrame(fi_data["adaboost"]["grouped_features"])
dt_enc = pd.DataFrame(fi_data["decision_tree"]["encoded_features"]).head(15)
ab_enc = pd.DataFrame(fi_data["adaboost"]["encoded_features"]).head(15)

if view_mode == "Grouped Original Features":
    merged = dt_group.merge(ab_group, on="feature", suffixes=("_dt", "_ab"))
    merged = merged.sort_values("importance_ab", ascending=True)

    fig_cmp = px.bar(
        merged,
        x=["importance_dt", "importance_ab"],
        y="feature",
        orientation="h",
        barmode="group",
        title="Grouped Feature Importance: Decision Tree vs. AdaBoost",
        labels={"value": "Relative Importance", "feature": "Original Feature", "variable": "Model"},
        color_discrete_sequence=["#3B82F6", "#14B8A6"],
    )
    fig_cmp.for_each_trace(
        lambda t: t.update(
            name="Decision Tree" if t.name == "importance_dt" else "AdaBoost"
        )
    )
    style_plotly_figure(fig_cmp, height=460)
    st.plotly_chart(fig_cmp, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Decision Tree — Grouped Features")
        render_dataframe(dt_group, use_container_width=True, hide_index=True)
    with c2:
        st.markdown("#### AdaBoost — Grouped Features")
        render_dataframe(ab_group, use_container_width=True, hide_index=True)
else:
    c1, c2 = st.columns(2)
    with c1:
        fig_dt = px.bar(
            dt_enc.sort_values("importance", ascending=True),
            x="importance",
            y="feature",
            orientation="h",
            title="Top 15 Encoded Features — Decision Tree",
            labels={"importance": "Importance", "feature": "Encoded Feature"},
            color_discrete_sequence=["#3B82F6"],
        )
        style_plotly_figure(fig_dt, height=460)
        st.plotly_chart(fig_dt, use_container_width=True)

    with c2:
        fig_ab = px.bar(
            ab_enc.sort_values("importance", ascending=True),
            x="importance",
            y="feature",
            orientation="h",
            title="Top 15 Encoded Features — AdaBoost",
            labels={"importance": "Importance", "feature": "Encoded Feature"},
            color_discrete_sequence=["#14B8A6"],
        )
        style_plotly_figure(fig_ab, height=460)
        st.plotly_chart(fig_ab, use_container_width=True)

top_ab = ab_group.iloc[0]
second_ab = ab_group.iloc[1]
render_insight_card(
    "What Drives Model Predictions Most?",
    (
        f"In the AdaBoost model, `{top_ab['feature']}` accounts for {top_ab['importance']*100:.1f}% "
        f"of split importance and `{second_ab['feature']}` accounts for {second_ab['importance']*100:.1f}%. "
        "This indicates that product price tier and outlet format carry the strongest statistical signal "
        "for predicting Item_Outlet_Sales (without implying direct causal manipulation)."
    ),
)
