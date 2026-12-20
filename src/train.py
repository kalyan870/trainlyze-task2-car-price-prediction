"""Train Linear Regression and tuned Lasso models on a reproducible split."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from .preprocessing import FEATURES, TARGET, clean_model_frame, load_dataset, make_preprocessor

RANDOM_STATE = 42
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0]


def split_data(frame: pd.DataFrame, test_size: float = 0.2, random_state: int = RANDOM_STATE):
    """Create an 80/20 split stratified on price quantile bins."""
    x, y = frame[FEATURES], frame[TARGET]
    bins = pd.qcut(y, q=5, labels=False, duplicates="drop")
    return train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=bins
    )


def fit_models(x_train: pd.DataFrame, y_train: pd.Series, random_state: int = RANDOM_STATE):
    """Fit Linear Regression and select Lasso alpha by training-only CV MAE."""
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    linear = Pipeline(
        [("preprocess", make_preprocessor()), ("regressor", LinearRegression())]
    )
    lasso = Pipeline(
        [
            ("preprocess", make_preprocessor()),
            ("regressor", Lasso(max_iter=50_000, random_state=random_state)),
        ]
    )
    search = GridSearchCV(
        lasso,
        {"regressor__alpha": ALPHAS},
        scoring="neg_mean_absolute_error",
        cv=cv,
        n_jobs=1,
        refit=True,
        return_train_score=True,
    )
    # Unseen car names in a validation fold are intentionally all-zero encoded;
    # OneHotEncoder warns for that expected case even with handle_unknown=ignore.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Found unknown categories in columns .* during transform.*",
            category=UserWarning,
        )
        linear_cv_mae = -cross_val_score(
            linear, x_train, y_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=1
        ).mean()
        linear.fit(x_train, y_train)
        search.fit(x_train, y_train)
    models = {"linear_regression": linear, "lasso": search.best_estimator_}
    cv_mae = {"linear_regression": float(linear_cv_mae), "lasso": float(-search.best_score_)}
    selected = min(cv_mae, key=cv_mae.get)
    return models, {
        "best_lasso_alpha": float(search.best_params_["regressor__alpha"]),
        "cv_mae": cv_mae,
        "selected_model": selected,
        "lasso_grid": [
            {"alpha": float(alpha), "cv_mae": float(-mean)}
            for alpha, mean in zip(ALPHAS, search.cv_results_["mean_test_score"])
        ],
    }


def train(data_path: str | Path, model_dir: str | Path, results_dir: str | Path) -> dict:
    """Train models, save the chosen fitted pipeline and reusable split artifacts."""
    raw = load_dataset(data_path)
    clean, duplicates_removed = clean_model_frame(raw)
    x_train, x_test, y_train, y_test = split_data(clean)
    models, info = fit_models(x_train, y_train)
    selected_model = models[info["selected_model"]]
    model_dir, results_dir = Path(model_dir), Path(results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, model_dir / "car_price_pipeline.joblib")
    joblib.dump(models, model_dir / "car_price_model_comparison.joblib")
    pd.DataFrame({"row_index": x_test.index, **{c: x_test[c].values for c in FEATURES}, TARGET: y_test.values}).to_csv(
        results_dir / "test_split.csv", index=False
    )
    summary = {
        "raw_rows": int(len(raw)),
        "model_rows": int(len(clean)),
        "exact_duplicate_rows_removed": int(duplicates_removed),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "test_size": 0.2,
        "random_state": RANDOM_STATE,
        **info,
        "target": TARGET,
        "target_unit": "dataset price units (lakhs of INR in the source dataset)",
    }
    (results_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    result = train(root / "data/raw/car_data.csv", root / "models", root / "results")
    print(json.dumps(result, indent=2))

