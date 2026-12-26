"""Model evaluation, residual diagnostics, and feature importance utilities."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ml.preprocessing import CATEGORICAL_ENGINEERED_FEATURES, NUMERIC_ENGINEERED_FEATURES


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 score for regression predictions."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 6),
    }


def extract_feature_importances(
    preprocessor: Any,
    model: Any,
    model_label: str,
) -> Dict[str, Any]:
    """Extract per-feature and grouped original-column importances from a fitted model."""
    column_transformer = preprocessor.named_steps["column_transformer"]
    raw_names = list(column_transformer.get_feature_names_out())
    importances = np.asarray(model.feature_importances_, dtype=float)

    clean_rows: List[Dict[str, Any]] = []
    grouped: Dict[str, float] = {
        col: 0.0 for col in (NUMERIC_ENGINEERED_FEATURES + CATEGORICAL_ENGINEERED_FEATURES)
    }

    for raw_name, imp in zip(raw_names, importances):
        if raw_name.startswith("num__"):
            clean_name = raw_name[len("num__"):]
            group_col = clean_name
        elif raw_name.startswith("cat__"):
            clean_name = raw_name[len("cat__"):]
            group_col = _match_categorical_column(clean_name)
        else:
            clean_name = raw_name
            group_col = raw_name

        clean_rows.append(
            {
                "feature": clean_name,
                "parent_feature": group_col,
                "importance": round(float(imp), 6),
            }
        )
        grouped[group_col] = grouped.get(group_col, 0.0) + float(imp)

    clean_rows.sort(key=lambda item: item["importance"], reverse=True)
    grouped_rows = [
        {"feature": col, "importance": round(val, 6)}
        for col, val in sorted(grouped.items(), key=lambda x: x[1], reverse=True)
    ]

    return {
        "model": model_label,
        "encoded_features": clean_rows,
        "grouped_features": grouped_rows,
    }


def _match_categorical_column(encoded_name: str) -> str:
    for col in sorted(CATEGORICAL_ENGINEERED_FEATURES, key=len, reverse=True):
        if encoded_name.startswith(f"{col}_"):
            return col
    return encoded_name


def build_validation_diagnostics(
    y_valid: np.ndarray | pd.Series,
    dt_preds: np.ndarray,
    ab_preds: np.ndarray,
    max_points: int = 800,
) -> Dict[str, Any]:
    """Create actual-vs-predicted and residual diagnostics from validation results."""
    y_arr = np.asarray(y_valid, dtype=float)
    dt_arr = np.asarray(dt_preds, dtype=float)
    ab_arr = np.asarray(ab_preds, dtype=float)

    dt_residuals = y_arr - dt_arr
    ab_residuals = y_arr - ab_arr

    n_total = len(y_arr)
    if n_total > max_points:
        rng = np.random.default_rng(42)
        indices = np.sort(rng.choice(n_total, size=max_points, replace=False))
    else:
        indices = np.arange(n_total)

    sample_points = [
        {
            "actual": round(float(y_arr[i]), 2),
            "decision_tree_pred": round(float(dt_arr[i]), 2),
            "adaboost_pred": round(float(ab_arr[i]), 2),
            "decision_tree_residual": round(float(dt_residuals[i]), 2),
            "adaboost_residual": round(float(ab_residuals[i]), 2),
        }
        for i in indices
    ]

    return {
        "total_validation_samples": int(n_total),
        "displayed_samples": len(sample_points),
        "decision_tree_residual_stats": _residual_summary(dt_residuals),
        "adaboost_residual_stats": _residual_summary(ab_residuals),
        "points": sample_points,
    }


def _residual_summary(residuals: np.ndarray) -> Dict[str, float]:
    return {
        "mean": round(float(np.mean(residuals)), 4),
        "std": round(float(np.std(residuals)), 4),
        "min": round(float(np.min(residuals)), 4),
        "median": round(float(np.median(residuals)), 4),
        "max": round(float(np.max(residuals)), 4),
    }


def select_better_model(
    dt_metrics: Dict[str, float],
    ab_metrics: Dict[str, float],
) -> Tuple[str, str]:
    """Compare validation RMSE and R2 to identify the better-performing model."""
    if ab_metrics["rmse"] < dt_metrics["rmse"]:
        winner = "AdaBoost Regressor"
        reason = (
            f"AdaBoost Regressor achieved lower validation RMSE ({ab_metrics['rmse']:.2f} vs "
            f"{dt_metrics['rmse']:.2f}) and higher R² ({ab_metrics['r2']:.4f} vs "
            f"{dt_metrics['r2']:.4f})."
        )
    elif dt_metrics["rmse"] < ab_metrics["rmse"]:
        winner = "Decision Tree Regressor"
        reason = (
            f"Decision Tree Regressor achieved lower validation RMSE ({dt_metrics['rmse']:.2f} vs "
            f"{ab_metrics['rmse']:.2f}) and higher R² ({dt_metrics['r2']:.4f} vs "
            f"{ab_metrics['r2']:.4f})."
        )
    else:
        winner = "Decision Tree Regressor" if dt_metrics["r2"] >= ab_metrics["r2"] else "AdaBoost Regressor"
        reason = "Both models achieved comparable validation RMSE; selected by highest R²."
    return winner, reason
