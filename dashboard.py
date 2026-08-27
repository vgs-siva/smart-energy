"""
dashboard.py
------------
Interactive Streamlit dashboard for the Smart Energy Consumption
Prediction project. Reads already-generated files -- no retraining,
no new analysis, purely presentation of existing results.

Run with: streamlit run dashboard.py

Sections:
    1. Dataset overview (real stats from our pipeline)
    2. EDA visuals (hour-of-day, day-of-week patterns)
    3. Model comparison table
    4. Feature importance (built-in vs. permutation)
"""

from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


# ── Page configuration ──────────────────────────────────────────────

st.set_page_config(
    page_title="Smart Energy Consumption Prediction",
    layout="wide",
)


# ── Cached data loading ──────────────────────────────────────────────
# Streamlit reruns the ENTIRE script top-to-bottom on every user
# interaction (e.g. moving a slider). Without caching, we'd reload and
# reprocess our 34,589-row CSV on every single click, which is wasteful
# and slow. @st.cache_data tells Streamlit: "only re-run this function
# if its inputs change; otherwise reuse the last result."

@st.cache_data
def load_features(path: str = "data/processed/features.csv") -> pd.DataFrame:
    """Load the feature-engineered dataset (cached across reruns)."""
    return pd.read_csv(path, index_col="datetime", parse_dates=True)


@st.cache_data
def load_comparison(path: str = "reports/model_comparison.csv") -> pd.DataFrame:
    """Load the model comparison results (cached across reruns)."""
    return pd.read_csv(path)


# ── Section 1: Dataset overview ──────────────────────────────────────

def render_dataset_overview(df: pd.DataFrame) -> None:
    """Display real dataset statistics -- shape, date range, target stats."""
    st.header("1. Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Rows", f"{len(df):,}")
    col2.metric("Date Range Start", str(df.index.min().date()))
    col3.metric("Date Range End", str(df.index.max().date()))
    col4.metric("Mean Power (kW)", f"{df['Global_active_power'].mean():.3f}")

    st.dataframe(df.head(10), use_container_width=True)


# ── Section 2: EDA visuals ──────────────────────────────────────────

def render_eda(df: pd.DataFrame) -> None:
    """Show hour-of-day and day-of-week consumption patterns, computed
    live from the loaded data (cheap to recompute, no need to cache)."""
    st.header("2. Exploratory Patterns")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Average Power by Hour of Day")
        hourly_avg = df.groupby(df.index.hour)["Global_active_power"].mean()
        fig, ax = plt.subplots()
        ax.plot(hourly_avg.index, hourly_avg.values, marker="o", color="darkorange")
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Average Power (kW)")
        ax.set_xticks(range(0, 24, 2))
        st.pyplot(fig)

    with col2:
        st.subheader("Average Power by Day of Week")
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        daily_avg = df.groupby(df.index.dayofweek)["Global_active_power"].mean()
        daily_avg.index = day_names
        fig, ax = plt.subplots()
        ax.bar(daily_avg.index, daily_avg.values, color="seagreen")
        ax.set_ylabel("Average Power (kW)")
        st.pyplot(fig)


# ── Section 3: Model comparison ──────────────────────────────────────

def render_model_comparison(comparison_df: pd.DataFrame) -> None:
    """Display the real model comparison table with the winner highlighted."""
    st.header("3. Model Comparison")

    best_model = comparison_df.iloc[0]["Model"]
    best_mae = comparison_df.iloc[0]["MAE"]
    baseline_mae = comparison_df[comparison_df["Model"] == "Linear Regression"]["MAE"].values[0]
    improvement = (1 - best_mae / baseline_mae) * 100

    col1, col2 = st.columns(2)
    col1.metric("Best Model", best_model)
    col2.metric("Improvement over Baseline", f"{improvement:.1f}%")

    st.dataframe(
        comparison_df.style.highlight_min(subset=["MAE", "RMSE"], color="lightgreen"),
        use_container_width=True,
    )


# ── Section 4: Feature importance ────────────────────────────────────

def render_feature_importance(image_path: str = "reports/figures/feature_importance.png") -> None:
    """Display the pre-generated feature importance comparison image."""
    st.header("4. Feature Importance")

    if Path(image_path).exists():
        st.image(image_path, use_container_width=True)
        st.caption(
            "Left: built-in (gain-based) importance. Right: permutation "
            "importance (test MAE increase when a feature is shuffled). "
            "Where the two disagree, permutation importance is the more "
            "trustworthy signal of genuine predictive contribution."
        )
    else:
        st.warning(
            f"Feature importance image not found at '{image_path}'. "
            "Run interpret_model.py first to generate it."
        )


# ── Main app ──────────────────────────────────────────────────────────

def main():
    st.title("Smart Energy Consumption Prediction Dashboard")
    st.markdown(
        "PBL Project — real results from the UCI Household Electric "
        "Power Consumption dataset."
    )

    try:
        df = load_features()
    except FileNotFoundError:
        st.error(
            "features.csv not found. Run build_features.py first to "
            "generate data/processed/features.csv."
        )
        return

    render_dataset_overview(df)
    render_eda(df)

    try:
        comparison_df = load_comparison()
        render_model_comparison(comparison_df)
    except FileNotFoundError:
        st.warning(
            "model_comparison.csv not found. Run compare_models.py "
            "first to generate reports/model_comparison.csv."
        )

    render_feature_importance()


if __name__ == "__main__":
    main()
