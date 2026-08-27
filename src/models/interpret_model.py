"""
interpret_model.py
-------------------
Model interpretation for the winning LightGBM model.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.inspection import permutation_importance

from src.models.train_baseline import chronological_split, TARGET_COL, EXCLUDE_COLS


def get_builtin_importance(model, feature_names: list) -> pd.DataFrame:
    """Extract LightGBM built-in (gain-based) feature importance."""
    importances = model.feature_importances_
    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def get_permutation_importance(model, X_test, y_test, n_repeats: int = 10) -> pd.DataFrame:
    """Compute permutation importance on the held-out test set."""
    result = permutation_importance(
        model, X_test, y_test, n_repeats=n_repeats, random_state=42,
        n_jobs=-1, scoring="neg_mean_absolute_error",
    )
    df = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })
    return df.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def plot_importance_comparison(builtin_df, perm_df,
                                  save_path: str = "reports/figures/feature_importance.png"):
    """Plot both importance types side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].barh(builtin_df["feature"][::-1], builtin_df["importance"][::-1], color="steelblue")
    axes[0].set_title("Built-in Feature Importance (Gain-based)")
    axes[0].set_xlabel("Importance")

    axes[1].barh(perm_df["feature"][::-1], perm_df["importance_mean"][::-1],
                 xerr=perm_df["importance_std"][::-1], color="darkorange")
    axes[1].set_title("Permutation Importance (Test MAE increase)")
    axes[1].set_xlabel("Mean MAE increase when shuffled (kW)")

    plt.tight_layout()
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"Saved feature importance comparison to: {out_path}")
    plt.close()


def interpret_pipeline(df: pd.DataFrame, model_path: str = "models/tuned_lightgbm.pkl") -> dict:
    """Full interpretation pipeline."""
    print("Step 1/3: Loading trained model and test data...")
    model = joblib.load(model_path)

    _, test_df = chronological_split(df, test_size=0.2)
    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

    print("\nStep 2/3: Computing built-in feature importance...")
    builtin_df = get_builtin_importance(model, feature_cols)
    print(builtin_df.to_string(index=False))

    print("\nStep 3/3: Computing permutation importance (this takes longer)...")
    perm_df = get_permutation_importance(model, X_test, y_test)
    print(perm_df.to_string(index=False))

    plot_importance_comparison(builtin_df, perm_df)

    print("\nTop 3 by built-in importance:", list(builtin_df["feature"].head(3)))
    print("Top 3 by permutation importance:", list(perm_df["feature"].head(3)))

    return {"builtin": builtin_df, "permutation": perm_df}


if __name__ == "__main__":
    input_path = Path("data/processed/features.csv")
    df = pd.read_csv(input_path, index_col="datetime", parse_dates=True)
    interpret_pipeline(df)
