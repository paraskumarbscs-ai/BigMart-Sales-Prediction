"""Pydantic schemas for BigMart Sales Prediction API requests and responses."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


VALID_FAT_CONTENT = {"Low Fat", "Regular", "Non-Edible", "LF", "low fat", "reg"}
VALID_ITEM_TYPES = {
    "Dairy",
    "Soft Drinks",
    "Meat",
    "Fruits and Vegetables",
    "Household",
    "Baking Goods",
    "Snack Foods",
    "Frozen Foods",
    "Breakfast",
    "Health and Hygiene",
    "Hard Drinks",
    "Canned",
    "Breads",
    "Starchy Foods",
    "Others",
    "Seafood",
}
VALID_OUTLET_IDENTIFIERS = {
    "OUT010",
    "OUT013",
    "OUT017",
    "OUT018",
    "OUT019",
    "OUT027",
    "OUT035",
    "OUT045",
    "OUT046",
    "OUT049",
}
VALID_OUTLET_SIZES = {"Small", "Medium", "High"}
VALID_OUTLET_LOCATIONS = {"Tier 1", "Tier 2", "Tier 3"}
VALID_OUTLET_TYPES = {
    "Grocery Store",
    "Supermarket Type1",
    "Supermarket Type2",
    "Supermarket Type3",
}


class PredictionInput(BaseModel):
    """Input payload for a single BigMart item-outlet sales prediction."""

    Item_Identifier: Optional[str] = Field(
        default=None,
        description="Optional unique product identifier (e.g., FDA15, DRC01, NCD19).",
        examples=["FDA15"],
    )
    Item_Weight: Optional[float] = Field(
        default=12.85,
        gt=0,
        le=50.0,
        description="Weight of the product in kg/units (between 0 and 50).",
        examples=[9.3],
    )
    Item_Fat_Content: str = Field(
        ...,
        description="Fat content category of the product.",
        examples=["Low Fat"],
    )
    Item_Visibility: float = Field(
        ...,
        ge=0.0,
        le=0.5,
        description="Percentage of total display area allocated to the product (0.0 to 0.5).",
        examples=[0.016047],
    )
    Item_Type: str = Field(
        ...,
        description="Product category.",
        examples=["Dairy"],
    )
    Item_MRP: float = Field(
        ...,
        gt=0.0,
        le=1000.0,
        description="Maximum Retail Price (list price) of the product.",
        examples=[249.8092],
    )
    Outlet_Identifier: str = Field(
        default="OUT049",
        description="Unique store identifier.",
        examples=["OUT049"],
    )
    Outlet_Establishment_Year: int = Field(
        ...,
        ge=1950,
        le=2030,
        description="Year the store was established.",
        examples=[1999],
    )
    Outlet_Size: Optional[str] = Field(
        default="Medium",
        description="Size of the store (Small, Medium, High).",
        examples=["Medium"],
    )
    Outlet_Location_Type: str = Field(
        ...,
        description="City tier of the store location (Tier 1, Tier 2, Tier 3).",
        examples=["Tier 1"],
    )
    Outlet_Type: str = Field(
        ...,
        description="Type of retail outlet.",
        examples=["Supermarket Type1"],
    )

    @field_validator("Item_Fat_Content")
    @classmethod
    def validate_fat_content(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned not in VALID_FAT_CONTENT:
            raise ValueError(
                f"Invalid Item_Fat_Content '{value}'. Allowed: Low Fat, Regular, Non-Edible."
            )
        return cleaned

    @field_validator("Item_Type")
    @classmethod
    def validate_item_type(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned not in VALID_ITEM_TYPES:
            raise ValueError(f"Invalid Item_Type '{value}'.")
        return cleaned

    @field_validator("Outlet_Identifier")
    @classmethod
    def validate_outlet_identifier(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if cleaned not in VALID_OUTLET_IDENTIFIERS:
            raise ValueError(
                f"Invalid Outlet_Identifier '{value}'. Must be one of {sorted(VALID_OUTLET_IDENTIFIERS)}."
            )
        return cleaned

    @field_validator("Outlet_Size")
    @classmethod
    def validate_outlet_size(cls, value: Optional[str]) -> Optional[str]:
        if value is None or str(value).strip() == "":
            return None
        cleaned = str(value).strip()
        if cleaned not in VALID_OUTLET_SIZES:
            raise ValueError(
                f"Invalid Outlet_Size '{value}'. Allowed: Small, Medium, High."
            )
        return cleaned

    @field_validator("Outlet_Location_Type")
    @classmethod
    def validate_location_type(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned not in VALID_OUTLET_LOCATIONS:
            raise ValueError(
                f"Invalid Outlet_Location_Type '{value}'. Allowed: Tier 1, Tier 2, Tier 3."
            )
        return cleaned

    @field_validator("Outlet_Type")
    @classmethod
    def validate_outlet_type(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned not in VALID_OUTLET_TYPES:
            raise ValueError(
                f"Invalid Outlet_Type '{value}'. Allowed: {sorted(VALID_OUTLET_TYPES)}."
            )
        return cleaned


class ModelPredictionDetail(BaseModel):
    """Prediction output and metadata for a single regression model."""

    model_name: str
    predicted_sales: float
    validation_rmse: Optional[float] = None
    validation_r2: Optional[float] = None


class PredictionResponse(BaseModel):
    """Response payload for single sales prediction."""

    record_id: int
    timestamp: str
    decision_tree_sales: float
    adaboost_sales: float
    difference: float
    percentage_difference: float
    recommended_model: str
    recommended_sales: float
    explanation: str
    input_summary: Dict[str, Any]


class BulkPredictionRow(BaseModel):
    """Single predicted row returned from bulk CSV inference."""

    row_index: int
    Item_Identifier: Optional[str] = None
    Item_Type: str
    Item_MRP: float
    Outlet_Identifier: str
    Outlet_Type: str
    decision_tree_predicted_sales: float
    adaboost_predicted_sales: float
    recommended_predicted_sales: float


class BulkPredictionResponse(BaseModel):
    """Response payload for bulk CSV sales predictions."""

    total_rows: int
    processed_rows: int
    recommended_model: str
    summary: Dict[str, Any]
    predictions: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    """API health and readiness response."""

    status: Literal["healthy", "degraded"]
    service: str
    version: str
    models_loaded: bool
    dataset_available: bool
    available_models: List[str]
    dataset_rows: int


class HistoryRecord(BaseModel):
    """Stored prediction history record."""

    id: int
    timestamp: str
    source: str
    item_type: str
    item_mrp: float
    outlet_identifier: str
    outlet_type: str
    decision_tree_sales: float
    adaboost_sales: float
    recommended_model: str
    input_payload: Dict[str, Any]
