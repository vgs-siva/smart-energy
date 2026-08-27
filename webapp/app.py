"""
app.py
------
Flask backend for "The Hour Ahead" Smart Energy Consumption Prediction site.

Now split into separate pages (Live Predictor / Patterns / Models / Why It
Works) sharing one navigation bar, instead of a single long scrolling page.
Each page route renders its own template; the REST API endpoints below are
shared across all pages and called live via JavaScript fetch().

Run with: python app.py   (from the webapp/ folder)
Then open: http://localhost:5000
"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train_baseline import TARGET_COL, EXCLUDE_COLS  # noqa: E402

app = Flask(__name__)

MODEL_PATH = PROJECT_ROOT / "models" / "tuned_lightgbm.pkl"
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
COMPARISON_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"

print("Loading trained model and data (once, at startup)...")
model = joblib.load(MODEL_PATH)
df = pd.read_csv(FEATURES_PATH, index_col="datetime", parse_dates=True)
comparison_df = pd.read_csv(COMPARISON_PATH)

FEATURE_COLS = [c for c in df.columns if c not in EXCLUDE_COLS]
print(f"Model loaded. Features expected: {FEATURE_COLS}")


# ── Page routes (one per nav link) ──────────────────────────────────

@app.route("/")
def home():
    return render_template("home.html", active_page="home")


@app.route("/patterns")
def patterns():
    return render_template("patterns.html", active_page="patterns")


@app.route("/models")
def models_page():
    return render_template("models.html", active_page="models")


@app.route("/importance")
def importance():
    return render_template("importance.html", active_page="importance")


# ── API: dataset overview ───────────────────────────────────────────

@app.route("/api/dataset-info")
def dataset_info():
    return jsonify({
        "total_rows": int(len(df)),
        "date_start": str(df.index.min().date()),
        "date_end": str(df.index.max().date()),
        "mean_power": round(float(df["Global_active_power"].mean()), 3),
        "max_power": round(float(df["Global_active_power"].max()), 3),
        "min_power": round(float(df["Global_active_power"].min()), 3),
    })


# ── API: EDA data for interactive charts ────────────────────────────

@app.route("/api/eda")
def eda_data():
    hourly_avg = df.groupby(df.index.hour)["Global_active_power"].mean()
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    daily_avg = df.groupby(df.index.dayofweek)["Global_active_power"].mean()

    return jsonify({
        "hourly": {
            "labels": [int(h) for h in hourly_avg.index],
            "values": [round(float(v), 4) for v in hourly_avg.values],
        },
        "daily": {
            "labels": day_names,
            "values": [round(float(v), 4) for v in daily_avg.values],
        },
    })


# ── API: model comparison table ─────────────────────────────────────

@app.route("/api/model-comparison")
def model_comparison():
    records = comparison_df.to_dict(orient="records")
    return jsonify(records)


# ── API: feature importance ─────────────────────────────────────────

@app.route("/api/feature-importance")
def feature_importance():
    """
    Compute built-in feature importance fresh from the loaded model.

    Uses explicit GAIN importance from the underlying booster (not the
    sklearn wrapper's model.feature_importances_, which silently defaults
    to a split-count metric) -- this matches the "gain-based" label shown
    on the page.
    """
    importances = model.booster_.feature_importance(importance_type='gain')
    result = sorted(
        zip(FEATURE_COLS, [round(float(i), 2) for i in importances]),
        key=lambda x: x[1], reverse=True,
    )
    return jsonify([{"feature": f, "importance": i} for f, i in result])


# ── API: LIVE prediction ─────────────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True)

    missing = [f for f in FEATURE_COLS if f not in payload]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        row = pd.DataFrame([{f: float(payload[f]) for f in FEATURE_COLS}])
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid numeric input: {e}"}), 400

    prediction = float(model.predict(row)[0])
    return jsonify({
        "predicted_power_kw": round(prediction, 4),
        "inputs_used": payload,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
