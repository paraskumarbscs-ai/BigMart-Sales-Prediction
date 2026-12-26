"""Reusable preprocessing and feature engineering pipeline for BigMart Sales."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


REFERENCE_YEAR = 2013

REQUIRED_FEATURE_COLUMNS: List[str] = [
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

ALL_INPUT_COLUMNS: List[str] = ["Item_Identifier", *REQUIRED_FEATURE_COLUMNS]

NUMERIC_ENGINEERED_FEATURES: List[str] = [
    "Item_Weight",
    "Item_Visibility",
    "Item_MRP",
    "Outlet_Years",
]

CATEGORICAL_ENGINEERED_FEATURES: List[str] = [
    "Item_Fat_Content",
    "Item_Type",
    "Item_Category",
    "Outlet_Identifier",
    "Outlet_Size",
    "Outlet_Location_Type",
    "Outlet_Type",
]

ITEM_TYPE_TO_CATEGORY: Dict[str, str] = {
    "Soft Drinks": "Drinks",
    "Hard Drinks": "Drinks",
    "Household": "Non-Consumable",
    "Health and Hygiene": "Non-Consumable",
    "Others": "Non-Consumable",
}

FAT_CONTENT_NORMALIZATION: Dict[str, str] = {
    "lf": "Low Fat",
    "low fat": "Low Fat",
    "low_fat": "Low Fat",
    "low-fat": "Low Fat",
    "reg": "Regular",
    "regular": "Regular",
    "non-edible": "Non-Edible",
    "non edible": "Non-Edible",
}


class BigMartFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-specific feature cleaner and imputer fitted strictly on training data.

    Handles:
    - Normalizing Item_Fat_Content variants (LF, low fat, reg).
    - Deriving Item_Category (Food, Drinks, Non-Consumable) from Item_Identifier
      with fallback to Item_Type when Item_Identifier is absent.
    - Marking Non-Consumable items as 'Non-Edible' fat content.
    - Imputing missing Item_Weight via Item_Identifier -> Item_Type -> global median.
    - Imputing zero/missing Item_Visibility via Item_Identifier -> Item_Type -> global median.
    - Imputing missing Outlet_Size via Outlet_Type mode -> global mode.
    - Computing Outlet_Years = max(0, 2013 - Outlet_Establishment_Year).
    """

    def __init__(self, reference_year: int = REFERENCE_YEAR) -> None:
        self.reference_year = reference_year

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "BigMartFeatureEngineer":
        df = self._prepare_base_frame(X)

        # Learn Item_Weight medians strictly from training split
        valid_weights = df.dropna(subset=["Item_Weight"])
        self.weight_by_id_: Dict[str, float] = (
            valid_weights.groupby("Item_Identifier")["Item_Weight"].median().to_dict()
            if "Item_Identifier" in valid_weights.columns
            else {}
        )
        self.weight_by_type_: Dict[str, float] = (
            valid_weights.groupby("Item_Type")["Item_Weight"].median().to_dict()
        )
        self.global_weight_median_: float = float(valid_weights["Item_Weight"].median())

        # Treat 0.0 Item_Visibility as missing display area during imputation statistics
        vis_series = df["Item_Visibility"].replace(0.0, np.nan)
        df_vis = df.assign(_vis=vis_series).dropna(subset=["_vis"])
        self.vis_by_id_: Dict[str, float] = (
            df_vis.groupby("Item_Identifier")["_vis"].mean().to_dict()
            if "Item_Identifier" in df_vis.columns
            else {}
        )
        self.vis_by_type_: Dict[str, float] = (
            df_vis.groupby("Item_Type")["_vis"].mean().to_dict()
        )
        self.global_vis_mean_: float = float(df_vis["_vis"].mean())

        # Learn Outlet_Size mode per Outlet_Type strictly from training split
        valid_sizes = df.dropna(subset=["Outlet_Size"])
        self.outlet_size_by_type_: Dict[str, str] = {}
        for outlet_type, group in valid_sizes.groupby("Outlet_Type"):
            modes = group["Outlet_Size"].mode()
            if not modes.empty:
                self.outlet_size_by_type_[str(outlet_type)] = str(modes.iloc[0])

        global_modes = valid_sizes["Outlet_Size"].mode()
        self.global_outlet_size_mode_: str = (
            str(global_modes.iloc[0]) if not global_modes.empty else "Medium"
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._prepare_base_frame(X)

        # 1. Derive Item_Category (vectorized for fast CV and inference)
        df["Item_Category"] = self._derive_item_category_series(df)

        # 2. Normalize Item_Fat_Content and align Non-Consumable items
        df["Item_Fat_Content"] = (
            df["Item_Fat_Content"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map(lambda val: FAT_CONTENT_NORMALIZATION.get(val, "Low Fat"))
        )
        df.loc[df["Item_Category"] == "Non-Consumable", "Item_Fat_Content"] = "Non-Edible"

        # 3. Impute Item_Weight
        missing_weight = df["Item_Weight"].isna()
        if missing_weight.any():
            if "Item_Identifier" in df.columns:
                id_fill = df.loc[missing_weight, "Item_Identifier"].map(self.weight_by_id_)
                df.loc[missing_weight, "Item_Weight"] = id_fill
            still_missing = df["Item_Weight"].isna()
            if still_missing.any():
                df.loc[still_missing, "Item_Weight"] = df.loc[
                    still_missing, "Item_Type"
                ].map(self.weight_by_type_)
            df["Item_Weight"] = df["Item_Weight"].fillna(self.global_weight_median_)

        # 4. Replace zero/missing Item_Visibility with learned positive mean
        df["Item_Visibility"] = pd.to_numeric(df["Item_Visibility"], errors="coerce")
        zero_or_missing_vis = df["Item_Visibility"].isna() | (df["Item_Visibility"] <= 0.0)
        if zero_or_missing_vis.any():
            if "Item_Identifier" in df.columns:
                vis_id_fill = df.loc[zero_or_missing_vis, "Item_Identifier"].map(self.vis_by_id_)
                df.loc[zero_or_missing_vis, "Item_Visibility"] = vis_id_fill
            still_invalid_vis = df["Item_Visibility"].isna() | (df["Item_Visibility"] <= 0.0)
            if still_invalid_vis.any():
                df.loc[still_invalid_vis, "Item_Visibility"] = df.loc[
                    still_invalid_vis, "Item_Type"
                ].map(self.vis_by_type_)
            df["Item_Visibility"] = df["Item_Visibility"].fillna(self.global_vis_mean_)

        # 5. Impute Outlet_Size
        df["Outlet_Size"] = df["Outlet_Size"].astype("object")
        missing_size = df["Outlet_Size"].isna() | (
            df["Outlet_Size"].astype(str).str.strip().isin(["", "nan", "None", "NaN"])
        )
        if missing_size.any():
            df.loc[missing_size, "Outlet_Size"] = (
                df.loc[missing_size, "Outlet_Type"]
                .map(self.outlet_size_by_type_)
                .fillna(self.global_outlet_size_mode_)
            )

        # 6. Compute store operating age relative to dataset reference year (2013)
        est_year = pd.to_numeric(df["Outlet_Establishment_Year"], errors="coerce").fillna(2000)
        df["Outlet_Years"] = (self.reference_year - est_year).clip(lower=0)

        return df[NUMERIC_ENGINEERED_FEATURES + CATEGORICAL_ENGINEERED_FEATURES]

    @staticmethod
    def _prepare_base_frame(X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if "Item_Identifier" not in df.columns:
            df["Item_Identifier"] = None
        for col in ["Item_Weight", "Item_Visibility", "Item_MRP", "Outlet_Establishment_Year"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    @staticmethod
    def _derive_item_category_series(df: pd.DataFrame) -> pd.Series:
        prefix_map = {"FD": "Food", "DR": "Drinks", "NC": "Non-Consumable"}
        fallback = df["Item_Type"].astype(str).str.strip().map(ITEM_TYPE_TO_CATEGORY).fillna("Food")
        if "Item_Identifier" not in df.columns:
            return fallback
        prefixes = (
            df["Item_Identifier"]
            .where(df["Item_Identifier"].notna(), "")
            .astype(str)
            .str.strip()
            .str.upper()
            .str[:2]
        )
        mapped = prefixes.map(prefix_map)
        return mapped.where(mapped.notna(), fallback)


def build_preprocessing_pipeline() -> Pipeline:
    """Create the full reusable scikit-learn preprocessing pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_ENGINEERED_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_ENGINEERED_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline(
        steps=[
            ("feature_engineer", BigMartFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )
