"""
tune_model.py
-------------
Hyperparameter tuning for LightGBM, the winning model from Session 10.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import joblib

import lightgbm as lgb
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.models.train_baseline import chronological_split, TARGET_COL, EXCLUDE_COLS


PARAM_DISTRIBUTIONS = {
    "n_estimators": [50, 100, 200, 300],
    "num_leaves": [15, 31, 63, 127],
    "max_depth": [-1, 5, 10, 15],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "min_child_samples": [5, 10, 20, 30],
}


def tune_lightgbm(X_train, y_train, n_iter: int = 30, n_splits: int = 5):
    """Search for better LightGBM hyperparameters using time-series-aware CV."""
    base_model = lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=-1)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        scoring="neg_mean_absolute_error",
        cv=tscv,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )

    print(f"Searching {n_iter} random combinations across {n_splits} chronological folds...")
    search.fit(X_train, y_train)

    print(f"\nBest parameters found: {search.best_params_}")
    print(f"Best CV MAE: {-search.best_score_:.4f} kW")

    return search


def tune_pipeline(df: pd.DataFrame, baseline_mae: float = 0.376, n_iter: int = 30,
                    model_save_path: str = "models/tuned_lightgbm.pkl") -> dict:
    """Full tuning pipeline: split, search, evaluate on held-out test set."""
    print("Step 1/3: Splitting data chronologically (80% train / 20% test)...")
    train_df, test_df = chronological_split(df, test_size=0.2)

    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

    print("\nStep 2/3: Running randomized search with time-series CV...")
    search = tune_lightgbm(X_train, y_train, n_iter=n_iter)
    best_model = search.best_estimator_

    print("\nStep 3/3: Evaluating tuned model on held-out test set...")
    y_pred = best_model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"\nTuned LightGBM test MAE:  {mae:.4f} kW")
    print(f"Tuned LightGBM test RMSE: {rmse:.4f} kW")

    improvement_vs_baseline = (1 - mae / baseline_mae) * 100
    print(f"\nImprovement over Linear Regression baseline ({baseline_mae:.4f} kW): {improvement_vs_baseline:.1f}%")

    out_path = Path(model_save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, out_path)
    print(f"\nSaved tuned model to: {out_path}")

    return {"mae": mae, "rmse": rmse, "best_params": search.best_params_}


if __name__ == "__main__":
    input_path = Path("data/processed/features.csv")
    df = pd.read_csv(input_path, index_col="datetime", parse_dates=True)
    tune_pipeline(df)
