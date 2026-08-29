"""
Train and evaluate student performance prediction models.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.preprocessing import (
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    SCALER_PATH,
    TARGET_COLUMN,
    fit_scaler,
    handle_missing_values,
    load_dataset,
    prepare_features,
    save_scaler,
    transform_features,
)

RANDOM_SEED = 42
TEST_SIZE = 0.2


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute regression evaluation metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"mae": round(float(mae), 4), "rmse": round(float(rmse), 4), "r2": round(float(r2), 4)}


def train_models(X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """Train candidate regression models."""
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }

    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
    return fitted


def print_evaluation_report(results: dict, best_model_name: str) -> None:
    """Print a formatted model comparison report."""
    print("\n" + "=" * 60)
    print("MODEL EVALUATION REPORT")
    print("=" * 60)

    for model_name, metrics in results.items():
        marker = " <-- SELECTED" if model_name == best_model_name else ""
        print(f"\n{model_name}{marker}")
        print(f"  MAE : {metrics['mae']:.4f}")
        print(f"  RMSE: {metrics['rmse']:.4f}")
        print(f"  R²  : {metrics['r2']:.4f}")

    print("\n" + "=" * 60)
    print(f"Best model selected: {best_model_name}")
    print("=" * 60)


def save_artifacts(
    model,
    scaler,
    metadata: dict,
) -> None:
    """Save model, scaler, and metadata to disk."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    save_scaler(scaler, SCALER_PATH)
    joblib.dump(metadata, METADATA_PATH)


def main() -> None:
    print("Loading dataset...")
    df = load_dataset()
    df = handle_missing_values(df)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    print(f"Loaded {len(df)} records with {len(FEATURE_COLUMNS)} features.")

    X_raw = prepare_features(df)
    y = df[TARGET_COLUMN].astype(float)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )

    scaler = fit_scaler(X_train_raw)
    X_train = transform_features(X_train_raw, scaler)
    X_test = transform_features(X_test_raw, scaler)

    print("Training models...")
    fitted_models = train_models(X_train, y_train)

    results = {}
    for name, model in fitted_models.items():
        predictions = model.predict(X_test)
        results[name] = evaluate_model(y_test.values, predictions)

    # Select best model by lowest RMSE, then highest R²
    best_model_name = min(
        results,
        key=lambda name: (results[name]["rmse"], -results[name]["r2"]),
    )
    best_model = fitted_models[best_model_name]
    best_metrics = results[best_model_name]

    metadata = {
        "model_name": best_model_name,
        "metrics": best_metrics,
        "all_model_results": results,
        "n_training_samples": int(len(X_train)),
        "n_features": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "random_seed": RANDOM_SEED,
    }

    save_artifacts(best_model, scaler, metadata)
    print_evaluation_report(results, best_model_name)

    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved scaler to: {SCALER_PATH}")
    print(f"Saved metadata to: {METADATA_PATH}")


if __name__ == "__main__":
    main()
