"""Training pipeline for BigMart Sales Prediction (Decision Tree & AdaBoost)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from ml.evaluate import (
    build_validation_diagnostics,
    compute_regression_metrics,
    extract_feature_importances,
    select_better_model,
)
from ml.preprocessing import build_preprocessing_pipeline


TARGET_COLUMN = "Item_Outlet_Sales"
REQUIRED_TRAINING_COLUMNS = {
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
    TARGET_COLUMN,
}


def train_models(
    dataset_path: Path,
    model_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Load dataset, tune & train Decision Tree and AdaBoost, evaluate, and save artifacts."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found at {dataset_path}. "
            "Please provide the BigMart Train.csv dataset containing Item_Outlet_Sales."
        )

    df = pd.read_csv(dataset_path)
    missing_cols = REQUIRED_TRAINING_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required supervised training columns: {sorted(missing_cols)}. "
            "Ensure you are using the labeled BigMart training dataset (not Test.csv)."
        )

    df = df.dropna(subset=[TARGET_COLUMN]).copy()
    if len(df) < 50:
        raise ValueError("Training dataset has too few valid rows to train and validate models.")

    X = df.drop(columns=[TARGET_COLUMN])
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    valid_mask = y.notna()
    X = X.loc[valid_mask].copy()
    y = y.loc[valid_mask].copy()

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Tune Decision Tree inside CV pipeline so preprocessing runs inside each fold
    dt_cv_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline()),
            ("regressor", DecisionTreeRegressor(random_state=random_state)),
        ]
    )
    dt_param_grid = {
        "regressor__max_depth": [4, 5, 6, 7, 8, 10],
        "regressor__min_samples_split": [10, 20, 40],
        "regressor__min_samples_leaf": [10, 20, 30, 50],
    }
    dt_search = GridSearchCV(
        estimator=dt_cv_pipeline,
        param_grid=dt_param_grid,
        scoring="neg_root_mean_squared_error",
        cv=5,
        n_jobs=1,
        refit=False,
    )
    dt_search.fit(X_train, y_train)
    best_dt_params = {
        k.replace("regressor__", ""): v for k, v in dt_search.best_params_.items()
    }

    # Tune AdaBoost inside CV pipeline
    ab_cv_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline()),
            (
                "regressor",
                AdaBoostRegressor(
                    estimator=DecisionTreeRegressor(random_state=random_state),
                    random_state=random_state,
                ),
            ),
        ]
    )
    ab_param_grid = {
        "regressor__estimator__max_depth": [3, 4, 5],
        "regressor__estimator__min_samples_leaf": [20],
        "regressor__n_estimators": [40, 80],
        "regressor__learning_rate": [0.03, 0.06],
        "regressor__loss": ["linear", "square"],
    }
    ab_search = GridSearchCV(
        estimator=ab_cv_pipeline,
        param_grid=ab_param_grid,
        scoring="neg_root_mean_squared_error",
        cv=3,
        n_jobs=1,
        refit=False,
    )
    ab_search.fit(X_train, y_train)
    raw_ab_params = {
        k.replace("regressor__", ""): v for k, v in ab_search.best_params_.items()
    }

    # Fit shared reusable preprocessing pipeline strictly on X_train
    preprocessor = build_preprocessing_pipeline()
    X_train_processed = preprocessor.fit_transform(X_train, y_train)
    X_valid_processed = preprocessor.transform(X_valid)

    # Train final Decision Tree model with best hyperparameters
    dt_model = DecisionTreeRegressor(
        random_state=random_state,
        **best_dt_params,
    )
    dt_model.fit(X_train_processed, y_train)

    # Train final AdaBoost model with best hyperparameters
    ab_base_depth = raw_ab_params.pop("estimator__max_depth")
    ab_base_leaf = raw_ab_params.pop("estimator__min_samples_leaf")
    ab_model = AdaBoostRegressor(
        estimator=DecisionTreeRegressor(
            max_depth=ab_base_depth,
            min_samples_leaf=ab_base_leaf,
            random_state=random_state,
        ),
        random_state=random_state,
        **raw_ab_params,
    )
    ab_model.fit(X_train_processed, y_train)

    # Evaluate on training and held-out validation splits
    dt_train_preds = np.clip(dt_model.predict(X_train_processed), 0.0, None)
    dt_valid_preds = np.clip(dt_model.predict(X_valid_processed), 0.0, None)

    ab_train_preds = np.clip(ab_model.predict(X_train_processed), 0.0, None)
    ab_valid_preds = np.clip(ab_model.predict(X_valid_processed), 0.0, None)

    dt_train_metrics = compute_regression_metrics(y_train, dt_train_preds)
    dt_valid_metrics = compute_regression_metrics(y_valid, dt_valid_preds)

    ab_train_metrics = compute_regression_metrics(y_train, ab_train_preds)
    ab_valid_metrics = compute_regression_metrics(y_valid, ab_valid_preds)

    winner, winner_reason = select_better_model(dt_valid_metrics, ab_valid_metrics)

    # Extract feature importances and validation diagnostics
    dt_importance = extract_feature_importances(preprocessor, dt_model, "Decision Tree Regressor")
    ab_importance = extract_feature_importances(preprocessor, ab_model, "AdaBoost Regressor")
    diagnostics = build_validation_diagnostics(y_valid, dt_valid_preds, ab_valid_preds)

    # Persist artifacts with Joblib
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, model_dir / "preprocessor.joblib")
    joblib.dump(dt_model, model_dir / "decision_tree_model.joblib")
    joblib.dump(ab_model, model_dir / "adaboost_model.joblib")

    report: Dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(dataset_path.name),
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "validation_rows": int(len(X_valid)),
            "raw_feature_count": int(X.shape[1]),
            "encoded_feature_count": int(X_train_processed.shape[1]),
            "target_column": TARGET_COLUMN,
        },
        "models": {
            "decision_tree": {
                "name": "Decision Tree Regressor",
                "best_params": best_dt_params,
                "cv_best_rmse": round(float(-dt_search.best_score_), 4),
                "train_metrics": dt_train_metrics,
                "validation_metrics": dt_valid_metrics,
            },
            "adaboost": {
                "name": "AdaBoost Regressor",
                "best_params": {
                    "base_estimator_max_depth": ab_base_depth,
                    "base_estimator_min_samples_leaf": ab_base_leaf,
                    **raw_ab_params,
                },
                "cv_best_rmse": round(float(-ab_search.best_score_), 4),
                "train_metrics": ab_train_metrics,
                "validation_metrics": ab_valid_metrics,
            },
        },
        "better_model": winner,
        "comparison_summary": winner_reason,
        "feature_importance": {
            "decision_tree": dt_importance,
            "adaboost": ab_importance,
            "note": (
                "Feature importances reflect each feature's relative contribution to reducing "
                "split impurity across the trained regression trees; they indicate predictive "
                "association rather than causal impact."
            ),
        },
        "validation_diagnostics": diagnostics,
    }

    with open(model_dir / "evaluation_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    return report


def main() -> None:
    backend_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train BigMart Sales Regression Models")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=backend_dir / "data" / "Train.csv",
        help="Path to the labeled BigMart training CSV dataset.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=backend_dir / "ml" / "models",
        help="Directory to write trained Joblib models and evaluation report.",
    )
    args = parser.parse_args()

    report = train_models(dataset_path=args.dataset, model_dir=args.model_dir)
    print(json.dumps(
        {
            "better_model": report["better_model"],
            "decision_tree_val": report["models"]["decision_tree"]["validation_metrics"],
            "adaboost_val": report["models"]["adaboost"]["validation_metrics"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
