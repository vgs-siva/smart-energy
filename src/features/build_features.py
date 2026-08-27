"""
build_features.py
------------------
Feature engineering for the Smart Energy Consumption Prediction project.
"""

from pathlib import Path
import pandas as pd
import numpy as np


MAX_INTERPOLATION_GAP_MINUTES = 10


def add_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract calendar-based features from the DatetimeIndex."""
    df = df.copy()
    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = df.index.month
    return df


def add_cyclical_hour_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode hour as sine/cosine pairs for its cyclical nature."""
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    return df


def add_lag_features(df: pd.DataFrame, target_col: str = "Global_active_power") -> pd.DataFrame:
    """Add lagged values of the target (1h ago, 24h ago)."""
    df = df.copy()
    df["power_lag_1h"] = df[target_col].shift(1)
    df["power_lag_24h"] = df[target_col].shift(24)
    return df


def add_rolling_features(df: pd.DataFrame, target_col: str = "Global_active_power",
                           window: int = 24) -> pd.DataFrame:
    """Add a rolling mean of the target, shifted to avoid leakage."""
    df = df.copy()
    df[f"rolling_mean_{window}h"] = df[target_col].shift(1).rolling(window=window).mean()
    return df


def build_features_pipeline(df: pd.DataFrame,
                              save_path: str = "data/processed/features.csv") -> pd.DataFrame:
    """Full feature engineering pipeline."""
    print("Step 1/4: Adding datetime features...")
    df = add_datetime_features(df)

    print("Step 2/4: Adding cyclical hour encoding...")
    df = add_cyclical_hour_features(df)

    print("Step 3/4: Adding lag features...")
    df = add_lag_features(df)

    print("Step 4/4: Adding rolling mean feature...")
    df = add_rolling_features(df)

    rows_before = len(df)
    df = df.dropna()
    rows_after = len(df)
    print()
    print(f"Dropped {rows_before - rows_after} rows with incomplete history.")
    print(f"Final shape: {df.shape}")

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path)
    print()
    print(f"Saved feature-engineered dataset to: {out_path}")

    return df


if __name__ == "__main__":
    input_path = Path("data/interim/cleaned_hourly.csv")
    df = pd.read_csv(input_path, index_col="datetime", parse_dates=True)
    build_features_pipeline(df)
