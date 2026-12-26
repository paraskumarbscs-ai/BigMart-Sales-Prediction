"""Streamlit multi-page entrypoint for BigMart Sales Prediction."""

from __future__ import annotations

import streamlit as st

from components.ui import check_and_render_sidebar_status, inject_custom_css


st.set_page_config(
    page_title="BigMart Sales Prediction | Decision Tree & AdaBoost",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
check_and_render_sidebar_status()

pages = [
    st.Page("pages/1_dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page("pages/2_sales_prediction.py", title="Sales Prediction", icon=":material/trending_up:"),
    st.Page("pages/3_model_comparison.py", title="Model Comparison", icon=":material/compare_arrows:"),
    st.Page("pages/4_data_explorer.py", title="Data Explorer", icon=":material/table_view:"),
    st.Page("pages/5_bulk_prediction.py", title="Bulk Prediction", icon=":material/upload_file:"),
    st.Page("pages/6_feature_importance.py", title="Feature Importance", icon=":material/bar_chart:"),
    st.Page("pages/7_prediction_history.py", title="Prediction History", icon=":material/history:"),
    st.Page("pages/8_about_project.py", title="About Project", icon=":material/info:"),
]

navigation = st.navigation(pages)
navigation.run()
