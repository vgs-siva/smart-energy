"""
train_baseline.py
------------------
Baseline model training for Smart Energy Consumption Prediction.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


TARGET_COL = "Global_active_power"

# FIX (Session 9): exclude same-timestamp electrical measurements.
# These are all measured at the SAME timestamp as the target and would
# not genuinely be available at prediction time -- including them
# caused severe data leakage (Global_intensity ~= P/V relationship).
EXCLUDE_COLS = [
    TARGET_COL,
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]


def chronological_split(df: pd.DataFrame, test_size: float = 0.2):
    """Split a time-indexed DataFrame chronologically (never randomly)."""
    df = df.sort_index()
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    print(f"Train period: {train_df.index.min()} to {train_df.index.max()} ({len(train_df):,} rows)")
    print(f"Test period:  {test_df.index.min()} to {test_df.index.max()} ({len(test_df):,} rows)")

    return train_df, test_df


def train_linear_regression(X_train, y_train) -> LinearRegression:
    """Train a simple Linear Regression baseline model."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test) -> dict:
    """Evaluate a trained model using MAE and RMSE."""
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print()
    print(f"Evaluation on test set ({len(y_test):,} rows):")
    print(f"  MAE  : {mae:.4f} kW")
    print(f"  RMSE : {rmse:.4f} kW")

    return {"mae": mae, "rmse": rmse}


def train_baseline_pipeline(df: pd.DataFrame,
                              model_save_path: str = "models/baseline_linear_regression.pkl") -> dict:
    """Full baseline training pipeline: split, train, evaluate, save."""
    print("Step 1/3: Splitting data chronologically (80% train / 20% test)...")
    train_df, test_df = chronological_split(df, test_size=0.2)

    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

    print()
    print(f"Using {len(feature_cols)} features: {feature_cols}")

    print()
    print("Step 2/3: Training Linear Regression baseline...")
    model = train_linear_regression(X_train, y_train)

    print()
    print("Step 3/3: Evaluating on held-out test set...")
    metrics = evaluate_model(model, X_test, y_test)

    out_path = Path(model_save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)
    print()
    print(f"Saved trained model to: {out_path}")

    return metrics


if __name__ == "__main__":
    input_path = Path("data/processed/features.csv")
    df = pd.read_csv(input_path, index_col="datetime", parse_dates=True)
    train_baseline_pipeline(df)
