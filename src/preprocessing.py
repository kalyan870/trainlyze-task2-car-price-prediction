"""Dataset validation and leakage-safe feature preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Selling_Price"
FEATURES = [
    "Car_Name", "Year", "Present_Price", "Kms_Driven", "Fuel_Type",
    "Seller_Type", "Transmission", "Owner",
]
NUMERIC_FEATURES = ["Year", "Present_Price", "Kms_Driven", "Owner"]
CATEGORICAL_FEATURES = ["Car_Name", "Fuel_Type", "Seller_Type", "Transmission"]


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read and validate the CarDekho-style CSV without modifying its contents."""
    frame = pd.read_csv(path)
    missing = sorted(set(FEATURES + [TARGET]) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    frame = frame[FEATURES + [TARGET]].copy()
    for column in NUMERIC_FEATURES + [TARGET]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype("string").str.strip()
    if frame[TARGET].isna().any() or (frame[TARGET] < 0).any():
        raise ValueError("Selling_Price must be present and non-negative.")
    return frame


def make_preprocessor() -> ColumnTransformer:
    """Build preprocessing whose imputers, scaler, and encoder fit within CV folds."""
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def clean_model_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove exact duplicate rows from the modeling copy and report the count."""
    clean = frame.drop_duplicates(subset=FEATURES + [TARGET], keep="first").copy()
    return clean, len(frame) - len(clean)


def validate_prediction_input(values: dict) -> pd.DataFrame:
    """Validate one raw car record and return columns in the model's input order."""
    if not isinstance(values, dict):
        raise TypeError("Car measurements must be provided as a dictionary.")
    missing = [key for key in FEATURES if key not in values]
    extra = sorted(set(values) - set(FEATURES))
    if missing or extra:
        raise ValueError(f"Missing features: {missing}; unexpected features: {extra}")
    row = pd.DataFrame([{key: values[key] for key in FEATURES}], columns=FEATURES)
    for column in NUMERIC_FEATURES:
        row[column] = pd.to_numeric(row[column], errors="raise")
    if row[NUMERIC_FEATURES].isna().any().any():
        raise ValueError("Numeric car measurements cannot be missing.")
    if not np.isfinite(row[NUMERIC_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Numeric car measurements must be finite.")
    if (row[["Present_Price", "Kms_Driven", "Owner"]] < 0).any().any():
        raise ValueError("Price, kilometers, and owner count cannot be negative.")
    for column in ["Year", "Owner"]:
        if not float(row.at[0, column]).is_integer():
            raise ValueError(f"{column} must be a whole number.")
    for column in CATEGORICAL_FEATURES:
        if pd.isna(row.at[0, column]) or not str(row.at[0, column]).strip():
            raise ValueError(f"{column} cannot be empty.")
        row[column] = str(row.at[0, column]).strip()
    return row

