"""
dataset_loader.py
-----------------
Handles downloading, caching, and initial inspection of the
UCI Household Electric Power Consumption dataset.
"""

import zipfile
import urllib.request
from pathlib import Path

import pandas as pd
import numpy as np


DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)

COLUMN_NAMES = [
    "Date", "Time", "Global_active_power", "Global_reactive_power",
    "Voltage", "Global_intensity", "Sub_metering_1",
    "Sub_metering_2", "Sub_metering_3",
]

MISSING_VALUE_MARKER = "?"


def download_dataset(raw_dir: str = "data/raw") -> Path:
    """Download the UCI dataset zip and extract the CSV (cached)."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    txt_file = raw_path / "household_power_consumption.txt"

    if txt_file.exists():
        print(f"[cache hit] Dataset already present at: {txt_file}")
        return txt_file

    zip_file = raw_path / "dataset.zip"
    print("Downloading dataset from UCI repository...")
    urllib.request.urlretrieve(DATASET_URL, zip_file)
    print(f"  ✓ Downloaded to {zip_file}")

    print("Extracting zip archive...")
    with zipfile.ZipFile(zip_file, "r") as z:
        z.extractall(raw_path)
    zip_file.unlink()
    print(f"  ✓ Extracted to {txt_file}")

    return txt_file


def load_raw(raw_dir: str = "data/raw") -> pd.DataFrame:
    """Load the raw UCI dataset into a DataFrame with minimal transforms."""
    txt_file = download_dataset(raw_dir)
    print()
    print(f"Loading dataset from {txt_file} ...")

    df = pd.read_csv(
        txt_file, sep=";", names=COLUMN_NAMES, header=0,
        na_values=MISSING_VALUE_MARKER, low_memory=False,
    )

    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S", dayfirst=True,
    )
    df = df.drop(columns=["Date", "Time"])
    df = df.set_index("datetime")
    df = df.sort_index()

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].astype("float32")

    print(f"  ✓ Loaded {len(df):,} rows × {df.shape[1]} columns")
    print(f"  ✓ Date range: {df.index.min()} → {df.index.max()}")

    return df


if __name__ == "__main__":
    df = load_raw()
    print(df.describe())
