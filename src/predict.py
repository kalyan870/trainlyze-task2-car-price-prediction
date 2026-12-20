"""Load the exported regression pipeline and estimate a used car's price."""

from __future__ import annotations

from pathlib import Path

import joblib

from .preprocessing import validate_prediction_input


def predict_price(car: dict, model_path: str | Path) -> float:
    """Return a model-estimated selling price in the source dataset's units."""
    model = joblib.load(model_path)
    row = validate_prediction_input(car)
    return float(model.predict(row)[0])

