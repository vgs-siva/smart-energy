"""
compare_models.py
------------------
Train and fairly compare multiple model types against the baseline.
"""

from pathlib import Path
import time

import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

import xgboost as xgb
import lightgbm as lgb

from src.models.train_baseline import chronological_split, TARGET_COL, EXCLUDE_COLS


def get_models() -> dict:
    """Define all models to compare, with sensible default hyperparameters."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoost": xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "LightGBM": lgb.LGBMRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1),
    }


def train_and_evaluate(name, model, X_train, y_train, X_test, y_test) -> dict:
    """Train one model, time it, and compute MAE/RMSE on the test set."""
    start = time.time()
    model.fit(X_train, y_train)
    train_seconds = time.time() - start

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"  {name:<20} MAE={mae:.4f}  RMSE={rmse:.4f}  (trained in {train_seconds:.1f}s)")

    return {"name": name, "mae": mae, "rmse": rmse,
            "train_seconds": train_seconds, "model": model}


def compare_models_pipeline(df: pd.DataFrame, models_dir: str = "models") -> pd.DataFrame:
    """Train and compare all defined models using identical split/features."""
    print("Splitting data chronologically (80% train / 20% test)...")
    train_df, test_df = chronological_split(df, test_size=0.2)

    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

    print()
    print(f"Using {len(feature_cols)} features: {feature_cols}")
    print()

    print("Training and evaluating all models:")
    models = get_models()
    results = []
    for name, model in models.items():
        result = train_and_evaluate(name, model, X_train, y_train, X_test, y_test)
        results.append(result)

    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        filename = r["name"].lower().replace(" ", "_") + ".pkl"
        joblib.dump(r["model"], out_dir / filename)

    summary = pd.DataFrame([
        {"Model": r["name"], "MAE": r["mae"], "RMSE": r["rmse"],
         "Train Time (s)": r["train_seconds"]}
        for r in results
    ]).sort_values("MAE").reset_index(drop=True)

    print()
    print("=" * 60)
    print("MODEL COMPARISON (sorted by MAE, best first)")
    print("=" * 60)
    print(summary.to_string(index=False))

    best_model_name = summary.iloc[0]["Model"]
    baseline_mae = summary[summary["Model"] == "Linear Regression"]["MAE"].values[0]
    best_mae = summary.iloc[0]["MAE"]
    improvement = (1 - best_mae / baseline_mae) * 100

    print()
    print(f"Best model: {best_model_name}")
    print(f"Improvement over Linear Regression baseline: {improvement:.1f}%")

    reports_dir = out_dir.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(reports_dir / "model_comparison.csv", index=False)

    return summary


if __name__ == "__main__":
    input_path = Path("data/processed/features.csv")
    df = pd.read_csv(input_path, index_col="datetime", parse_dates=True)
    compare_models_pipeline(df)
