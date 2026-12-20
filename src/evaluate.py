"""Evaluate both trained regressors and create assignment-ready charts."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .preprocessing import FEATURES, TARGET, clean_model_frame, load_dataset
from .train import split_data


def evaluate(data_path: str | Path, model_dir: str | Path, results_dir: str | Path) -> dict:
    root = Path(data_path).resolve().parents[2]
    raw = load_dataset(data_path)
    clean, _ = clean_model_frame(raw)
    x_train, x_test, y_train, y_test = split_data(clean)
    models = joblib.load(Path(model_dir) / "car_price_model_comparison.joblib")
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    scores: dict[str, dict] = {}
    prediction_frame = pd.DataFrame({"actual_selling_price": y_test.to_numpy()})
    for name, model in models.items():
        pred_test = model.predict(x_test)
        pred_train = model.predict(x_train)
        residuals = y_test.to_numpy() - pred_test
        scores[name] = {
            "train_r2": float(r2_score(y_train, pred_train)),
            "test_r2": float(r2_score(y_test, pred_test)),
            "test_mae": float(mean_absolute_error(y_test, pred_test)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred_test))),
            "residual_variance": float(np.var(residuals, ddof=1)),
            "test_rows": int(len(y_test)),
        }
        prediction_frame[f"{name}_prediction"] = pred_test
        prediction_frame[f"{name}_residual"] = residuals
    training = json.loads((results_dir / "training_summary.json").read_text(encoding="utf-8"))
    selected = training["selected_model"]
    selected_prediction = prediction_frame[f"{selected}_prediction"].to_numpy()
    selected_residual = y_test.to_numpy() - selected_prediction
    metrics = {
        "models": scores,
        "selected_model": selected,
        "selection_basis": "lower 5-fold cross-validation MAE on the training split",
        "best_lasso_alpha": training["best_lasso_alpha"],
        "target": TARGET,
        "target_unit": training["target_unit"],
        "test_residual_variance": float(np.var(selected_residual, ddof=1)),
    }
    (results_dir / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    prediction_frame.to_csv(results_dir / "test_predictions.csv", index=False)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name in models:
        axes[0].scatter(y_test, prediction_frame[f"{name}_prediction"], alpha=0.75, label=name.replace("_", " "))
    low = min(float(y_test.min()), float(prediction_frame[[c for c in prediction_frame if c.endswith("_prediction")]].min().min()))
    high = max(float(y_test.max()), float(prediction_frame[[c for c in prediction_frame if c.endswith("_prediction")]].max().max()))
    axes[0].plot([low, high], [low, high], "k--", linewidth=1, label="Perfect prediction")
    axes[0].set(title="Predicted vs Actual Selling Price", xlabel="Actual price (dataset units)", ylabel="Predicted price (dataset units)")
    axes[0].legend()
    axes[1].scatter(selected_prediction, selected_residual, alpha=0.75)
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set(title=f"Residuals: {selected.replace('_', ' ')}", xlabel="Predicted price (dataset units)", ylabel="Actual − predicted")
    fig.tight_layout()
    fig.savefig(results_dir / "predicted_vs_actual_and_residuals.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(selected_residual, bins=20, kde=True, ax=ax)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set(title="Selected Model Residual Distribution", xlabel="Residual (actual − predicted; dataset units)", ylabel="Test observations")
    fig.tight_layout()
    fig.savefig(results_dir / "residual_distribution.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return metrics


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(evaluate(root / "data/raw/car_data.csv", root / "models", root / "results"), indent=2))

