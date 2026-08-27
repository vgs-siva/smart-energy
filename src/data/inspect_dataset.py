"""
inspect_dataset.py
-------------------
Beginner-friendly script: import the UCI Household Electric Power
Consumption dataset and inspect it column by column.

Run from the project root (with venv activated):
    python -m src.data.inspect_dataset
"""

import pandas as pd
import numpy as np

# Reuse the loader we already built — no need to duplicate logic
from src.data.dataset_loader import load_raw


def main():
    # ── Step 1: Import ──────────────────────────────────────────────
    # load_raw() handles: downloading (if not cached), parsing dates,
    # replacing '?' with NaN, and downcasting to float32.
    df = load_raw()

    # ── Step 2: Structural inspection ───────────────────────────────
    print("\n--- Shape ---")
    print(f"Rows: {df.shape[0]:,}  |  Columns: {df.shape[1]}")

    print("\n--- Data types ---")
    print(df.dtypes)

    print("\n--- First 5 rows ---")
    print(df.head())

    print("\n--- Date range ---")
    print(f"From {df.index.min()} to {df.index.max()}")

    # ── Step 3: Semantic inspection (column meanings) ───────────────
    column_meanings = {
        "Global_active_power":   "Real power consumed (kW) — main prediction target",
        "Global_reactive_power": "Reactive power (kW) — non-useful power from motors/etc.",
        "Voltage":               "Supply voltage (V)",
        "Global_intensity":      "Total current drawn (A)",
        "Sub_metering_1":        "Kitchen circuit energy (Wh)",
        "Sub_metering_2":        "Laundry room circuit energy (Wh)",
        "Sub_metering_3":        "Water heater / AC circuit energy (Wh)",
    }
    print("\n--- Column meanings ---")
    for col, meaning in column_meanings.items():
        print(f"  {col:<24} → {meaning}")

    # ── Step 4: Missing values ──────────────────────────────────────
    print("\n--- Missing values per column ---")
    print(df.isnull().sum())

    # ── Step 5: Basic statistics ─────────────────────────────────────
    print("\n--- Summary statistics ---")
    print(df.describe().round(3))


if __name__ == "__main__":
    main()
