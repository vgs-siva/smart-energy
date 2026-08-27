"""
preprocess.py
-------------
Cleaning and preprocessing functions for the UCI Household Electric
Power Consumption dataset.
"""

from pathlib import Path
import pandas as pd
import numpy as np


SANITY_BOUNDS = {
    "Global_active_power":   (0, 20),
    "Global_reactive_power": (0, 5),
    "Voltage":               (200, 260),
    "Global_intensity":      (0, 100),
    "Sub_metering_1":        (0, 100),
    "Sub_metering_2":        (0, 100),
    "Sub_metering_3":        (0, 100),
}

MAX_INTERPOLATION_GAP_MINUTES = 10


def handle_missing_values(df: pd.DataFrame, max_gap: int = MAX_INTERPOLATION_GAP_MINUTES) -> pd.DataFrame:
    """Fill short gaps via time-aware interpolation; leave long gaps as NaN."""
    df = df.copy()
    for col in df.columns:
        is_na = df[col].isna()
        block_id = (is_na != is_na.shift()).cumsum()
        gap_lengths = is_na.groupby(block_id).transform("sum")
        fillable_mask = is_na & (gap_lengths <= max_gap)
        interpolated = df[col].interpolate(method="time")
        df.loc[fillable_mask, col] = interpolated.loc[fillable_mask]
    return df


def resample_data(df: pd.DataFrame, freq: str = "h") -> pd.DataFrame:
    """Resample to hourly. FIX: sum(min_count=1) avoids fabricated zeros
    for sub-metering columns when an entire hour is missing."""
    mean_cols = ["Global_active_power", "Global_reactive_power",
                 "Voltage", "Global_intensity"]
    sum_cols = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]

    resampled = pd.concat([
        df[mean_cols].resample(freq).mean(),
        df[sum_cols].resample(freq).sum(min_count=1),
    ], axis=1)

    return resampled[df.columns]


def apply_sanity_bounds(df: pd.DataFrame, bounds: dict = SANITY_BOUNDS) -> pd.DataFrame:
    """Replace physically implausible values with NaN."""
    df = df.copy()
    report = {}
    for col, (low, high) in bounds.items():
        if col not in df.columns:
            continue
        invalid_mask = (df[col] < low) | (df[col] > high)
        count = invalid_mask.sum()
        if count > 0:
            df.loc[invalid_mask, col] = np.nan
        report[col] = int(count)

    print()
    print("Sanity bound check — implausible values replaced with NaN:")
    for col, count in report.items():
        print(f"  {col:<24} {count:,} values flagged")
    return df


def preprocess_pipeline(df: pd.DataFrame, resample_freq: str = "h",
                          save_path: str = "data/interim/cleaned_hourly.csv") -> pd.DataFrame:
    """Full pipeline: sanity bounds -> missing value handling -> resampling."""
    print("Step 1/3: Applying sanity bounds...")
    df = apply_sanity_bounds(df)

    print()
    print("Step 2/3: Handling missing values (time-aware interpolation)...")
    before_na = df.isna().sum().sum()
    df = handle_missing_values(df)
    after_na = df.isna().sum().sum()
    print(f"  NaNs before: {before_na:,} → after: {after_na:,}")

    print()
    print(f"Step 3/3: Resampling to frequency '{resample_freq}'...")
    df_resampled = resample_data(df, freq=resample_freq)
    print(f"  Rows after resampling: {len(df_resampled):,}")

    nan_rows = df_resampled.isna().any(axis=1).sum()
    print(f"  Rows with at least one NaN after resampling: {nan_rows:,}")

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_resampled.to_csv(out_path)
    print()
    print(f"Saved cleaned dataset to: {out_path}")

    return df_resampled


if __name__ == "__main__":
    from src.data.dataset_loader import load_raw
    raw_df = load_raw()
    preprocess_pipeline(raw_df)
