"""Analytics, EDA, and business insights service backed by the real BigMart dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ml.preprocessing import FAT_CONTENT_NORMALIZATION, ITEM_TYPE_TO_CATEGORY


class DatasetAnalyticsService:
    """Loads and computes real exploratory metrics and insights from Train.csv."""

    def __init__(self, dataset_path: Path) -> None:
        self.dataset_path = dataset_path
        self._df: Optional[pd.DataFrame] = None
        self._dashboard_cache: Optional[Dict[str, Any]] = None
        self._summary_cache: Optional[Dict[str, Any]] = None

    @property
    def is_available(self) -> bool:
        return self.dataset_path.exists()

    def load_dataframe(self, force_reload: bool = False) -> pd.DataFrame:
        if self._df is not None and not force_reload:
            return self._df
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found at {self.dataset_path}")
        df = pd.read_csv(self.dataset_path)
        self._df = df
        self._dashboard_cache = None
        self._summary_cache = None
        return df

    def invalidate_cache(self) -> None:
        self._df = None
        self._dashboard_cache = None
        self._summary_cache = None

    def get_row_count(self) -> int:
        if not self.is_available:
            return 0
        return int(len(self.load_dataframe()))

    def get_dashboard_data(self, evaluation_report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Compute KPI metrics, category/outlet breakdowns, distributions, and insights."""
        if self._dashboard_cache is None:
            df = self.load_dataframe().copy()
            df["Item_Fat_Normalized"] = (
                df["Item_Fat_Content"]
                .astype(str)
                .str.strip()
                .str.lower()
                .map(lambda v: FAT_CONTENT_NORMALIZATION.get(v, "Low Fat"))
            )
            df["Item_Category"] = df.apply(self._derive_category, axis=1)

            total_records = int(len(df))
            avg_sales = float(df["Item_Outlet_Sales"].mean())
            median_sales = float(df["Item_Outlet_Sales"].median())
            total_sales = float(df["Item_Outlet_Sales"].sum())
            avg_mrp = float(df["Item_MRP"].mean())

            outlet_perf = (
                df.groupby(["Outlet_Identifier", "Outlet_Type", "Outlet_Location_Type"], dropna=False)
                .agg(
                    avg_sales=("Item_Outlet_Sales", "mean"),
                    total_sales=("Item_Outlet_Sales", "sum"),
                    record_count=("Item_Outlet_Sales", "count"),
                    avg_mrp=("Item_MRP", "mean"),
                    establishment_year=("Outlet_Establishment_Year", "first"),
                )
                .reset_index()
                .sort_values("avg_sales", ascending=False)
            )
            best_by_avg = outlet_perf.iloc[0]
            best_by_total = outlet_perf.sort_values("total_sales", ascending=False).iloc[0]

            outlet_type_summary = (
                df.groupby("Outlet_Type")
                .agg(
                    avg_sales=("Item_Outlet_Sales", "mean"),
                    median_sales=("Item_Outlet_Sales", "median"),
                    total_sales=("Item_Outlet_Sales", "sum"),
                    record_count=("Item_Outlet_Sales", "count"),
                )
                .reset_index()
                .sort_values("avg_sales", ascending=False)
            )

            item_type_summary = (
                df.groupby("Item_Type")
                .agg(
                    avg_sales=("Item_Outlet_Sales", "mean"),
                    total_sales=("Item_Outlet_Sales", "sum"),
                    record_count=("Item_Outlet_Sales", "count"),
                    avg_mrp=("Item_MRP", "mean"),
                )
                .reset_index()
                .sort_values("avg_sales", ascending=False)
            )

            item_cat_summary = (
                df.groupby("Item_Category")
                .agg(
                    avg_sales=("Item_Outlet_Sales", "mean"),
                    total_sales=("Item_Outlet_Sales", "sum"),
                    record_count=("Item_Outlet_Sales", "count"),
                )
                .reset_index()
                .sort_values("avg_sales", ascending=False)
            )

            location_summary = (
                df.groupby("Outlet_Location_Type")
                .agg(
                    avg_sales=("Item_Outlet_Sales", "mean"),
                    total_sales=("Item_Outlet_Sales", "sum"),
                    record_count=("Item_Outlet_Sales", "count"),
                )
                .reset_index()
                .sort_values("avg_sales", ascending=False)
            )

            # Sales histogram bins
            counts, bin_edges = np.histogram(df["Item_Outlet_Sales"].dropna(), bins=30)
            sales_histogram = [
                {
                    "bin_start": round(float(bin_edges[i]), 2),
                    "bin_end": round(float(bin_edges[i + 1]), 2),
                    "bin_label": f"{bin_edges[i]:,.0f}-{bin_edges[i + 1]:,.0f}",
                    "count": int(counts[i]),
                }
                for i in range(len(counts))
            ]

            # MRP vs Sales relationship (correlation + binned averages + sample points)
            mrp_sales_corr = float(df["Item_MRP"].corr(df["Item_Outlet_Sales"]))
            df["MRP_Band"] = pd.cut(
                df["Item_MRP"],
                bins=[0, 70, 135, 200, 300],
                labels=["Low (<=70)", "Medium (70-135)", "High (135-200)", "Premium (>200)"],
            )
            mrp_band_summary = (
                df.groupby("MRP_Band", observed=False)
                .agg(
                    avg_sales=("Item_Outlet_Sales", "mean"),
                    record_count=("Item_Outlet_Sales", "count"),
                )
                .reset_index()
            )
            sample_df = df.sample(n=min(600, len(df)), random_state=42)
            mrp_scatter = [
                {
                    "Item_MRP": round(float(row["Item_MRP"]), 2),
                    "Item_Outlet_Sales": round(float(row["Item_Outlet_Sales"]), 2),
                    "Outlet_Type": str(row["Outlet_Type"]),
                    "Item_Type": str(row["Item_Type"]),
                }
                for _, row in sample_df.iterrows()
            ]

            self._dashboard_cache = {
                "kpis": {
                    "total_records": total_records,
                    "average_sales": round(avg_sales, 2),
                    "median_sales": round(median_sales, 2),
                    "total_sales": round(total_sales, 2),
                    "average_mrp": round(avg_mrp, 2),
                    "best_outlet_identifier": str(best_by_avg["Outlet_Identifier"]),
                    "best_outlet_type": str(best_by_avg["Outlet_Type"]),
                    "best_outlet_avg_sales": round(float(best_by_avg["avg_sales"]), 2),
                    "best_outlet_total_identifier": str(best_by_total["Outlet_Identifier"]),
                    "best_outlet_total_sales": round(float(best_by_total["total_sales"]), 2),
                    "mrp_sales_correlation": round(mrp_sales_corr, 4),
                },
                "sales_distribution": sales_histogram,
                "outlet_analysis": self._round_records(outlet_perf),
                "outlet_type_analysis": self._round_records(outlet_type_summary),
                "item_type_analysis": self._round_records(item_type_summary),
                "item_category_analysis": self._round_records(item_cat_summary),
                "location_analysis": self._round_records(location_summary),
                "mrp_band_analysis": [
                    {
                        "mrp_band": str(row["MRP_Band"]),
                        "avg_sales": round(float(row["avg_sales"]), 2),
                        "record_count": int(row["record_count"]),
                    }
                    for _, row in mrp_band_summary.iterrows()
                ],
                "mrp_scatter_sample": mrp_scatter,
            }

        result = dict(self._dashboard_cache)
        result["business_insights"] = self._generate_insights(result, evaluation_report)
        return result

    def get_dataset_summary(self) -> Dict[str, Any]:
        """Compute full schema, missing-value, duplicate, and distribution profile."""
        if self._summary_cache is not None:
            return self._summary_cache

        df = self.load_dataframe()
        columns_info: List[Dict[str, Any]] = []
        for col in df.columns:
            missing_count = int(df[col].isna().sum())
            columns_info.append(
                {
                    "column": col,
                    "dtype": str(df[col].dtype),
                    "non_null_count": int(df[col].notna().sum()),
                    "missing_count": missing_count,
                    "missing_pct": round((missing_count / len(df)) * 100.0, 2),
                    "unique_count": int(df[col].nunique(dropna=True)),
                }
            )

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_summary: List[Dict[str, Any]] = []
        for col in numeric_cols:
            series = df[col].dropna()
            numeric_summary.append(
                {
                    "column": col,
                    "count": int(series.count()),
                    "mean": round(float(series.mean()), 4),
                    "std": round(float(series.std()), 4),
                    "min": round(float(series.min()), 4),
                    "p25": round(float(series.quantile(0.25)), 4),
                    "median": round(float(series.median()), 4),
                    "p75": round(float(series.quantile(0.75)), 4),
                    "max": round(float(series.max()), 4),
                }
            )

        filter_options = {
            "Item_Type": sorted(df["Item_Type"].dropna().unique().tolist()),
            "Outlet_Type": sorted(df["Outlet_Type"].dropna().unique().tolist()),
            "Outlet_Location_Type": sorted(df["Outlet_Location_Type"].dropna().unique().tolist()),
            "Outlet_Size": sorted(df["Outlet_Size"].dropna().unique().tolist()),
            "Outlet_Identifier": sorted(df["Outlet_Identifier"].dropna().unique().tolist()),
            "Item_Fat_Content": sorted(df["Item_Fat_Content"].dropna().unique().tolist()),
        }

        self._summary_cache = {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "duplicate_rows": int(df.duplicated().sum()),
            "total_missing_cells": int(df.isna().sum().sum()),
            "zero_visibility_count": int((df["Item_Visibility"] == 0).sum()),
            "columns_info": columns_info,
            "numeric_summary": numeric_summary,
            "filter_options": filter_options,
        }
        return self._summary_cache

    def query_records(
        self,
        item_type: Optional[str] = None,
        outlet_type: Optional[str] = None,
        outlet_location_type: Optional[str] = None,
        outlet_size: Optional[str] = None,
        outlet_identifier: Optional[str] = None,
        mrp_min: Optional[float] = None,
        mrp_max: Optional[float] = None,
        limit: int = 200,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """Filter dataset rows for interactive exploration and visualization."""
        df = self.load_dataframe()
        filtered = df.copy()

        if item_type and item_type != "All":
            filtered = filtered[filtered["Item_Type"] == item_type]
        if outlet_type and outlet_type != "All":
            filtered = filtered[filtered["Outlet_Type"] == outlet_type]
        if outlet_location_type and outlet_location_type != "All":
            filtered = filtered[filtered["Outlet_Location_Type"] == outlet_location_type]
        if outlet_size and outlet_size != "All":
            if outlet_size == "Missing":
                filtered = filtered[filtered["Outlet_Size"].isna()]
            else:
                filtered = filtered[filtered["Outlet_Size"] == outlet_size]
        if outlet_identifier and outlet_identifier != "All":
            filtered = filtered[filtered["Outlet_Identifier"] == outlet_identifier]
        if mrp_min is not None:
            filtered = filtered[filtered["Item_MRP"] >= mrp_min]
        if mrp_max is not None:
            filtered = filtered[filtered["Item_MRP"] <= mrp_max]

        total_filtered = int(len(filtered))
        page_df = filtered.iloc[offset : offset + limit].copy()
        records = page_df.replace({np.nan: None}).to_dict(orient="records")

        # Return filtered column arrays for Plotly distributions (capped at 3000 for speed)
        dist_df = filtered.head(3000)
        distributions = {
            "Item_Outlet_Sales": [round(float(x), 2) for x in dist_df["Item_Outlet_Sales"].dropna()],
            "Item_MRP": [round(float(x), 2) for x in dist_df["Item_MRP"].dropna()],
            "Item_Weight": [round(float(x), 2) for x in dist_df["Item_Weight"].dropna()],
            "Item_Visibility": [round(float(x), 5) for x in dist_df["Item_Visibility"].dropna()],
            "Item_Type_counts": (
                filtered["Item_Type"].value_counts().reset_index().rename(
                    columns={"index": "category", "Item_Type": "category", "count": "count"}
                ).to_dict(orient="records")
            ),
            "Outlet_Type_counts": (
                filtered["Outlet_Type"].value_counts().reset_index().rename(
                    columns={"index": "category", "Outlet_Type": "category", "count": "count"}
                ).to_dict(orient="records")
            ),
        }

        return {
            "total_filtered_rows": total_filtered,
            "returned_rows": len(records),
            "offset": offset,
            "limit": limit,
            "records": records,
            "distributions": distributions,
        }

    @staticmethod
    def _derive_category(row: pd.Series) -> str:
        item_id = row.get("Item_Identifier")
        if pd.notna(item_id):
            prefix = str(item_id).strip().upper()[:2]
            if prefix == "FD":
                return "Food"
            if prefix == "DR":
                return "Drinks"
            if prefix == "NC":
                return "Non-Consumable"
        return ITEM_TYPE_TO_CATEGORY.get(str(row.get("Item_Type", "")).strip(), "Food")

    @staticmethod
    def _round_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
        cleaned = df.copy()
        for col in cleaned.select_dtypes(include=[np.floating]).columns:
            cleaned[col] = cleaned[col].round(2)
        return cleaned.to_dict(orient="records")

    @staticmethod
    def _generate_insights(
        dashboard: Dict[str, Any],
        evaluation_report: Optional[Dict[str, Any]],
    ) -> List[Dict[str, str]]:
        insights: List[Dict[str, str]] = []
        kpis = dashboard["kpis"]
        outlet_types = dashboard["outlet_type_analysis"]
        item_types = dashboard["item_type_analysis"]

        if outlet_types:
            top_type = outlet_types[0]
            low_type = outlet_types[-1]
            ratio = round(top_type["avg_sales"] / max(low_type["avg_sales"], 1.0), 1)
            insights.append(
                {
                    "title": "Outlet Format Performance Gap",
                    "detail": (
                        f"{top_type['Outlet_Type']} leads all store formats with average sales of "
                        f"{top_type['avg_sales']:,.2f} across {top_type['record_count']:,} records, "
                        f"which is ~{ratio}x higher than {low_type['Outlet_Type']} "
                        f"({low_type['avg_sales']:,.2f})."
                    ),
                }
            )

        if item_types:
            top_item = item_types[0]
            top_vol = max(item_types, key=lambda x: x["total_sales"])
            insights.append(
                {
                    "title": "Top Revenue & Average-Sales Categories",
                    "detail": (
                        f"{top_item['Item_Type']} records the highest average item-outlet sales "
                        f"({top_item['avg_sales']:,.2f}), while {top_vol['Item_Type']} generates "
                        f"the highest cumulative sales ({top_vol['total_sales']:,.2f} across "
                        f"{top_vol['record_count']:,} records)."
                    ),
                }
            )

        insights.append(
            {
                "title": "Price-Sales Association (Item_MRP)",
                "detail": (
                    f"Item_MRP shows a positive linear correlation (r = {kpis['mrp_sales_correlation']:.3f}) "
                    "with Item_Outlet_Sales. Higher MRP tiers consistently achieve higher revenue per "
                    "store-item pair, though store format strongly moderates the slope."
                ),
            }
        )

        if evaluation_report:
            better = evaluation_report.get("better_model", "")
            ab_imp = (
                evaluation_report.get("feature_importance", {})
                .get("adaboost", {})
                .get("grouped_features", [])
            )
            if ab_imp:
                top_feats = ", ".join(
                    f"{row['feature']} ({row['importance'] * 100:.1f}%)" for row in ab_imp[:3]
                )
                insights.append(
                    {
                        "title": "Key Predictive Signals (Non-Causal)",
                        "detail": (
                            f"{better} achieved the strongest validation fit. Top grouped predictive "
                            f"features are {top_feats}. These reflect statistical predictive contribution, "
                            "not causal drivers."
                        ),
                    }
                )

        return insights
