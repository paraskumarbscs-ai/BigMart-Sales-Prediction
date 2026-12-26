"""Inference engine loading persisted Joblib preprocessor and regression models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd


class BigMartPredictor:
    """Loads saved preprocessor, Decision Tree, and AdaBoost models for inference."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.preprocessor: Any = None
        self.decision_tree_model: Any = None
        self.adaboost_model: Any = None
        self.evaluation_report: Dict[str, Any] = {}
        self.is_loaded: bool = False

    def load(self) -> bool:
        """Load persisted Joblib models and evaluation report from disk."""
        prep_path = self.model_dir / "preprocessor.joblib"
        dt_path = self.model_dir / "decision_tree_model.joblib"
        ab_path = self.model_dir / "adaboost_model.joblib"
        report_path = self.model_dir / "evaluation_report.json"

        if not (prep_path.exists() and dt_path.exists() and ab_path.exists()):
            self.is_loaded = False
            return False

        self.preprocessor = joblib.load(prep_path)
        self.decision_tree_model = joblib.load(dt_path)
        self.adaboost_model = joblib.load(ab_path)

        if report_path.exists():
            with open(report_path, "r", encoding="utf-8") as fh:
                self.evaluation_report = json.load(fh)
        else:
            self.evaluation_report = {}

        self.is_loaded = True
        return True

    def ensure_loaded(self) -> None:
        """Raise clear error if model artifacts are unavailable."""
        if not self.is_loaded:
            loaded = self.load()
            if not loaded:
                raise RuntimeError(
                    f"Trained model artifacts were not found in '{self.model_dir}'. "
                    "Run backend/ml/train.py first to train and save the models."
                )

    @property
    def recommended_model_name(self) -> str:
        return self.evaluation_report.get("better_model", "AdaBoost Regressor")

    def predict_dataframe(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Run identical training preprocessing and predict with both models."""
        self.ensure_loaded()
        features_processed = self.preprocessor.transform(df)
        dt_preds = np.clip(self.decision_tree_model.predict(features_processed), 0.0, None)
        ab_preds = np.clip(self.adaboost_model.predict(features_processed), 0.0, None)
        return {
            "decision_tree": dt_preds,
            "adaboost": ab_preds,
        }

    def predict_single(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Predict sales for a single record dictionary."""
        df = pd.DataFrame([payload])
        preds = self.predict_dataframe(df)
        dt_val = round(float(preds["decision_tree"][0]), 2)
        ab_val = round(float(preds["adaboost"][0]), 2)

        rec_model = self.recommended_model_name
        rec_val = ab_val if "AdaBoost" in rec_model else dt_val
        diff = round(ab_val - dt_val, 2)
        base = dt_val if dt_val > 0 else 1.0
        pct_diff = round((diff / base) * 100.0, 2)

        explanation = self._explain_prediction(payload, dt_val, ab_val, rec_model, rec_val)

        return {
            "decision_tree_sales": dt_val,
            "adaboost_sales": ab_val,
            "difference": diff,
            "percentage_difference": pct_diff,
            "recommended_model": rec_model,
            "recommended_sales": rec_val,
            "explanation": explanation,
        }

    @staticmethod
    def _explain_prediction(
        payload: Dict[str, Any],
        dt_val: float,
        ab_val: float,
        rec_model: str,
        rec_val: float,
    ) -> str:
        mrp = float(payload.get("Item_MRP", 0))
        outlet_type = str(payload.get("Outlet_Type", "Unknown"))
        outlet_id = str(payload.get("Outlet_Identifier", ""))
        item_type = str(payload.get("Item_Type", ""))

        mrp_tier = (
            "premium price tier"
            if mrp >= 180
            else ("mid-high price tier" if mrp >= 120 else ("mid price tier" if mrp >= 70 else "budget price tier"))
        )
        spread = abs(ab_val - dt_val)
        agreement = (
            "closely aligned"
            if spread < 150
            else ("moderately aligned" if spread < 400 else "showing notable divergence")
        )
        return (
            f"For a {item_type} product at MRP {mrp:.2f} ({mrp_tier}) sold in {outlet_id} "
            f"({outlet_type}), Decision Tree predicts {dt_val:,.2f} while AdaBoost predicts "
            f"{ab_val:,.2f} ({agreement}, Δ {spread:,.2f}). Based on lower validation error, "
            f"{rec_model} ({rec_val:,.2f}) is recommended."
        )
