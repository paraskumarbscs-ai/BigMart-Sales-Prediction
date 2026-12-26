"""Sales Prediction page — Single item-outlet prediction using Decision Tree & AdaBoost."""

from __future__ import annotations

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


OUTLET_PROFILES = {
    "OUT010": {"year": 1998, "size": "Unknown (Auto-Impute)", "loc": "Tier 3", "type": "Grocery Store"},
    "OUT013": {"year": 1987, "size": "High", "loc": "Tier 3", "type": "Supermarket Type1"},
    "OUT017": {"year": 2007, "size": "Unknown (Auto-Impute)", "loc": "Tier 2", "type": "Supermarket Type1"},
    "OUT018": {"year": 2009, "size": "Medium", "loc": "Tier 3", "type": "Supermarket Type2"},
    "OUT019": {"year": 1985, "size": "Small", "loc": "Tier 1", "type": "Grocery Store"},
    "OUT027": {"year": 1985, "size": "Medium", "loc": "Tier 3", "type": "Supermarket Type3"},
    "OUT035": {"year": 2004, "size": "Small", "loc": "Tier 2", "type": "Supermarket Type1"},
    "OUT045": {"year": 2002, "size": "Unknown (Auto-Impute)", "loc": "Tier 2", "type": "Supermarket Type1"},
    "OUT046": {"year": 1997, "size": "Small", "loc": "Tier 1", "type": "Supermarket Type1"},
    "OUT049": {"year": 1999, "size": "Medium", "loc": "Tier 1", "type": "Supermarket Type1"},
}

ITEM_TYPES = [
    "Dairy",
    "Fruits and Vegetables",
    "Snack Foods",
    "Household",
    "Frozen Foods",
    "Baking Goods",
    "Canned",
    "Soft Drinks",
    "Health and Hygiene",
    "Meat",
    "Hard Drinks",
    "Breads",
    "Starchy Foods",
    "Breakfast",
    "Others",
    "Seafood",
]

render_hero(
    badge="Real-Time ML Inference",
    title="Sales Prediction Engine",
    subtitle=(
        "Enter product and outlet attributes below to generate side-by-side sales forecasts "
        "from both Decision Tree and AdaBoost Regression via the FastAPI REST API."
    ),
)

# Preset selector outside form so users can prefill realistic scenarios quickly
preset = st.selectbox(
    "Quick Scenario Preset (optional)",
    [
        "Custom Input",
        "High-MRP Dairy at Supermarket Type1 (OUT049)",
        "Mid-MRP Snack at Flagship Supermarket Type3 (OUT027)",
        "Budget Soft Drink at Grocery Store (OUT010)",
    ],
)

defaults = {
    "item_id": "FDA15",
    "weight": 9.30,
    "fat": "Low Fat",
    "vis": 0.016,
    "item_type": "Dairy",
    "mrp": 249.81,
    "outlet_id": "OUT049",
    "year": 1999,
    "size": "Medium",
    "loc": "Tier 1",
    "otype": "Supermarket Type1",
}

if preset == "Mid-MRP Snack at Flagship Supermarket Type3 (OUT027)":
    defaults.update(
        {
            "item_id": "FDP10",
            "weight": 14.5,
            "fat": "Regular",
            "vis": 0.045,
            "item_type": "Snack Foods",
            "mrp": 165.40,
            "outlet_id": "OUT027",
            "year": 1985,
            "size": "Medium",
            "loc": "Tier 3",
            "otype": "Supermarket Type3",
        }
    )
elif preset == "Budget Soft Drink at Grocery Store (OUT010)":
    defaults.update(
        {
            "item_id": "DRC01",
            "weight": 5.92,
            "fat": "Low Fat",
            "vis": 0.068,
            "item_type": "Soft Drinks",
            "mrp": 48.27,
            "outlet_id": "OUT010",
            "year": 1998,
            "size": "Unknown (Auto-Impute)",
            "loc": "Tier 3",
            "otype": "Grocery Store",
        }
    )

with st.form("single_prediction_form"):
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### Product Features")
        item_identifier = st.text_input(
            "Item Identifier (Optional)",
            value=defaults["item_id"],
            help="Optional product code (e.g., FDA15, DRC01, NCD19). Prefix helps infer Food/Drinks/Non-Consumable.",
        )
        item_type = st.selectbox(
            "Item Type",
            ITEM_TYPES,
            index=ITEM_TYPES.index(defaults["item_type"]),
        )
        item_mrp = st.number_input(
            "Item MRP (List Price)",
            min_value=1.0,
            max_value=500.0,
            value=float(defaults["mrp"]),
            step=1.0,
        )
        item_weight = st.number_input(
            "Item Weight",
            min_value=0.5,
            max_value=40.0,
            value=float(defaults["weight"]),
            step=0.25,
        )
        item_fat = st.selectbox(
            "Item Fat Content",
            ["Low Fat", "Regular", "Non-Edible"],
            index=["Low Fat", "Regular", "Non-Edible"].index(defaults["fat"]),
        )
        item_visibility = st.number_input(
            "Item Visibility (Display Area Share)",
            min_value=0.0,
            max_value=0.40,
            value=float(defaults["vis"]),
            step=0.005,
            format="%.4f",
            help="Values of 0.0 are automatically imputed using the item/category average learned during training.",
        )

    with col_b:
        st.markdown("#### Outlet Features")
        outlet_ids = sorted(OUTLET_PROFILES.keys())
        outlet_id = st.selectbox(
            "Outlet Identifier",
            outlet_ids,
            index=outlet_ids.index(defaults["outlet_id"]),
        )
        outlet_type_opts = ["Grocery Store", "Supermarket Type1", "Supermarket Type2", "Supermarket Type3"]
        outlet_type = st.selectbox(
            "Outlet Type",
            outlet_type_opts,
            index=outlet_type_opts.index(defaults["otype"]),
        )
        outlet_loc_opts = ["Tier 1", "Tier 2", "Tier 3"]
        outlet_loc = st.selectbox(
            "Outlet Location Type",
            outlet_loc_opts,
            index=outlet_loc_opts.index(defaults["loc"]),
        )
        outlet_size_opts = ["Small", "Medium", "High", "Unknown (Auto-Impute)"]
        outlet_size = st.selectbox(
            "Outlet Size",
            outlet_size_opts,
            index=outlet_size_opts.index(defaults["size"]),
        )
        outlet_year = st.number_input(
            "Outlet Establishment Year",
            min_value=1980,
            max_value=2025,
            value=int(defaults["year"]),
            step=1,
        )

    submitted = st.form_submit_button("Predict Item Outlet Sales", type="primary", use_container_width=True)

with st.expander("BigMart Store Reference Profiles (OUT010 – OUT049)", expanded=False):
    import pandas as pd
    ref_rows = [
        {
            "Outlet_Identifier": oid,
            "Outlet_Type": info["type"],
            "Location_Type": info["loc"],
            "Outlet_Size": info["size"],
            "Established": info["year"],
        }
        for oid, info in OUTLET_PROFILES.items()
    ]
    render_dataframe(pd.DataFrame(ref_rows), use_container_width=True, hide_index=True)

if submitted:
    payload = {
        "Item_Identifier": item_identifier.strip() or None,
        "Item_Weight": float(item_weight),
        "Item_Fat_Content": item_fat,
        "Item_Visibility": float(item_visibility),
        "Item_Type": item_type,
        "Item_MRP": float(item_mrp),
        "Outlet_Identifier": outlet_id,
        "Outlet_Establishment_Year": int(outlet_year),
        "Outlet_Size": None if outlet_size.startswith("Unknown") else outlet_size,
        "Outlet_Location_Type": outlet_loc,
        "Outlet_Type": outlet_type,
    }

    client = BigMartAPIClient()
    try:
        with st.spinner("Sending prediction request to FastAPI backend..."):
            result = client.predict_single(payload)
    except BackendAPIError as exc:
        show_backend_error(exc)
        st.stop()

    # Save to session prediction history
    history_list = st.session_state.setdefault("session_history", [])
    history_list.insert(
        0,
        {
            "id": result["record_id"],
            "timestamp": result["timestamp"],
            "source": "Single Prediction",
            "item_type": payload["Item_Type"],
            "item_mrp": payload["Item_MRP"],
            "outlet_identifier": payload["Outlet_Identifier"],
            "outlet_type": payload["Outlet_Type"],
            "decision_tree_sales": result["decision_tree_sales"],
            "adaboost_sales": result["adaboost_sales"],
            "recommended_model": result["recommended_model"],
        },
    )

    st.success(f"Prediction completed (Record #{result['record_id']}).")

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card(
            "Decision Tree Prediction",
            f"{result['decision_tree_sales']:,.2f}",
            "Single Regression Tree",
        )
    with k2:
        render_kpi_card(
            "AdaBoost Prediction",
            f"{result['adaboost_sales']:,.2f}",
            f"Δ {result['difference']:+,.2f} ({result['percentage_difference']:+.1f}%)",
        )
    with k3:
        render_kpi_card(
            f"Recommended ({result['recommended_model'].split()[0]})",
            f"{result['recommended_sales']:,.2f}",
            "Selected via validation RMSE",
        )

    st.info(result["explanation"])

    fig_cmp = go.Figure(
        data=[
            go.Bar(
                x=["Decision Tree Regressor", "AdaBoost Regressor"],
                y=[result["decision_tree_sales"], result["adaboost_sales"]],
                text=[
                    f"{result['decision_tree_sales']:,.2f}",
                    f"{result['adaboost_sales']:,.2f}",
                ],
                textposition="outside",
                marker_color=["#3B82F6", "#14B8A6"],
            )
        ]
    )
    fig_cmp.update_layout(
        title="Model Forecast Comparison",
        yaxis_title="Predicted Item Outlet Sales",
    )
    style_plotly_figure(fig_cmp, height=340)
    st.plotly_chart(fig_cmp, use_container_width=True)
