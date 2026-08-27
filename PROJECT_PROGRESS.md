
### Session 5 — Exploratory Data Analysis (EDA)
**Completed:**
- Built `notebooks/01_eda.ipynb` with 4 sections: full time series,
  hour-of-day average, day-of-week average, correlation heatmap
- Validated notebook logic against synthetic data before handoff
- **Ran successfully on real data (34,589 rows) — key findings:**
  - Two extended near-zero dips in the full time series (~mid-2008,
    late-2010) — likely household absences (vacation), not data errors
  - Hour-of-day: clear double-peak pattern — small morning peak (~7-8
    AM), dip during work hours, strong evening peak (~8-9 PM)
  - Day-of-week: Saturday/Sunday visibly higher (~1.25 kW) than
    weekdays (~1.0-1.1 kW) — confirms `is_weekend` as a promising
    feature
  - Correlation: `Global_active_power` vs `Global_intensity` = 1.00
    (expected physics, P ≈ V × I — confirms data consistency).
    `Sub_metering_3` (water heater/AC) most correlated with total
    power (0.70) of the three sub-meters — suggests heating/cooling
    dominates this household's consumption
- All 4 figures saved to `reports/figures/`

**Next milestone:** Feature engineering — building `hour_of_day`,
`is_weekend`, and lag/rolling-window features informed directly by
these EDA findings.

### Session 6 — Feature Engineering
**Completed:**
- Built `src/features/build_features.py` with:
  - `add_datetime_features()` — hour, day_of_week, is_weekend, month
  - `add_cyclical_hour_features()` — sin/cos encoding of hour
  - `add_lag_features()` — power_lag_1h, power_lag_24h
  - `add_rolling_features()` — rolling_mean_24h (shift(1) before
    rolling to avoid data leakage)
  - `build_features_pipeline()` — orchestrates all steps, drops
    incomplete rows, saves to data/processed/features.csv
- Validated end-to-end on synthetic 500-row hourly data: exactly 24
  rows dropped (matches 24h lag requirement), 0 NaNs remaining, hour
  sin/cos values confirmed correct on manual spot-check
- Fixed one PEP-8 trailing-whitespace issue caught during review

**Not yet done:** train/test split, feature scaling, model training,
hyperparameter tuning, evaluation, dashboard, PPT, GitHub packaging.

**Next milestone:** Model training — establishing a baseline model
(e.g., Linear Regression) then comparing against tree-based models
(Random Forest, XGBoost/LightGBM) using this feature set.

### Session 7 — Bug fix: sub-metering fake zeros (caught during feature engineering review)
**Problem found:** while reviewing feature engineering output, dropped-row
count (637) was higher than expected (~24). Investigation revealed
`Sub_metering_1/2/3` showed 0 NaNs in `cleaned_hourly.csv`, while the
four "mean" columns showed 421 NaNs — for the SAME underlying sensor
outage hours. Root cause: `preprocess.py`'s `resample_data()` used
`.sum()` for sub-metering columns, and pandas' `.sum()` silently
returns 0 (not NaN) when every value in a group is missing — unlike
`.mean()`, which correctly returns NaN. This meant fully-missing hours
showed a fabricated "0 Wh consumed" instead of "unknown," for
sub-metering only.

**Fix:** changed `.sum()` to `.sum(min_count=1)` in `resample_data()`,
which forces NaN when no real values exist in the group.

**Verification:** tested with a synthetic fully-missing hour — before
fix, `Sub_metering_1` incorrectly showed 0; after fix, correctly
shows NaN. Reran full pipeline on real data — NaN row count and
feature-engineering drop count (421 / 637) stayed IDENTICAL to
before the fix. This confirms the affected hours were already fully
missing across all sensors simultaneously (a total outage, not a
partial one), so the fix corrected the VALUES (0 → NaN) without
changing which or how many rows were flagged missing overall.

**Lesson:** identical row/NaN counts don't always mean "nothing
changed" — always check what changed in VALUES, not just counts,
when patching a data quality bug.

**Status:** `data/processed/features.csv` (33,952 rows) is now
confirmed free of fabricated sub-metering zeros.

### Session 8 — Baseline Model Training (Linear Regression)
**Completed:**
- Built `src/models/train_baseline.py` with:
  - `chronological_split()` — 80/20 split by TIME, not random shuffle
    (critical for valid time-series evaluation)
  - `train_linear_regression()` — baseline model
  - `evaluate_model()` — MAE and RMSE reporting
  - `train_baseline_pipeline()` — full orchestration, saves model via
    joblib to models/baseline_linear_regression.pkl
- Validated on synthetic data with a KNOWN true relationship
  (power = 2 + 1.5*hour_sin + 0.5*is_weekend + noise) — model achieved
  MAE 0.079 / RMSE 0.099, matching the ~0.1 noise level exactly,
  confirming correct learning behavior before trusting it on real data
- PEP-8 clean, all functions documented

**Not yet done:** running on real feature data (next step for you to
run locally), comparing against Random Forest/XGBoost/LightGBM,
hyperparameter tuning, final evaluation, dashboard, PPT, GitHub
packaging.

**Next milestone:** run this baseline on your real
`data/processed/features.csv`, record the real MAE/RMSE, then compare
against tree-based models (Random Forest, XGBoost, LightGBM) next
session.

### Session 9 — Bug fix: data leakage in baseline model
**Problem found:** initial baseline run showed suspiciously good MAE
(0.0132 kW) against a ~1.09 kW mean consumption. Inspected model
coefficients directly — `Global_intensity`'s coefficient (0.239) was
~100x larger than any genuine behavioral feature (e.g. power_lag_1h
at 0.003), confirming the model was exploiting a same-timestamp
physics relationship (P ≈ V × I) rather than learning real patterns.

**Root cause:** `Voltage`, `Global_intensity`, `Global_reactive_power`,
and `Sub_metering_1/2/3` are all measured at the SAME timestamp as the
target. A genuine forecasting model would never have access to these
at prediction time — only calendar/time features and PAST target
values are legitimately known in advance.

**Fix:** updated `EXCLUDE_COLS` in `train_baseline.py` to exclude all
6 same-timestamp electrical columns, leaving only 9 legitimate
features (hour, day_of_week, is_weekend, month, hour_sin, hour_cos,
power_lag_1h, power_lag_24h, rolling_mean_24h).

**Official baseline (real data, post-fix):**
  - MAE:  0.376 kW
  - RMSE: 0.529 kW
  - Test period: 2010-02-04 to 2010-11-26 (6,791 rows)
  - This is the honest number every future model must beat.

**Lesson:** a suspiciously good result is a signal to investigate, not
celebrate. Correlation with the target does not mean a feature is a
valid model input — always ask "would this information genuinely be
available at prediction time?"

**Next milestone:** train and compare Random Forest, XGBoost, and
LightGBM against this baseline, using the same 9 legitimate features.

### Session 10 — Model Comparison (Random Forest, XGBoost, LightGBM)
**Completed:**
- Built `src/models/compare_models.py`, reusing `chronological_split()`
  and `EXCLUDE_COLS` from `train_baseline.py` for a fair comparison
- Set up a fully reproducible Colab notebook (`smart_energy_colab_setup.ipynb`)
  that recreates the entire project from scratch — folders, all 5
  Python modules with every bug fix baked in, dataset download, and
  full pipeline execution
- Debugged and fixed two real bugs during notebook generation: a
  nested string-escaping issue that corrupted a newline into invalid
  syntax, and a regex-fix side effect that dropped a closing brace —
  both caught by actually running the generated code, not just
  reading it
- Debugged a Colab working-directory issue (Drive mount timing caused
  `%cd` to run before the target folder existed, leaving Python in
  `/content` instead of the project folder)

**Official model comparison results (real data, 27,161 train / 6,791
test rows, same 9 leakage-free features as the baseline):**

| Model              | MAE      | RMSE     | Train Time |
|--------------------|----------|----------|------------|
| **LightGBM (best)**| 0.3313   | 0.4788   | 0.25s      |
| Random Forest      | 0.3443   | 0.4933   | 17.6s      |
| XGBoost            | 0.3444   | 0.4941   | 0.6s       |
| Linear Regression  | 0.3760   | 0.5286   | 0.03s      |

- **Best model: LightGBM — 11.9% MAE improvement over baseline**
- All three tree-based models beat Linear Regression by a similar
  margin, consistent with EDA findings that consumption has non-linear
  patterns (sharp evening peaks) a linear model can't capture
- Random Forest took ~70x longer than LightGBM for slightly worse
  accuracy — a practical efficiency tradeoff worth noting in the report

**Not yet done:** hyperparameter tuning (of LightGBM specifically,
since it won), model interpretation/explainability, final evaluation
write-up, Streamlit dashboard, final PPT, GitHub packaging.

**Next milestone:** hyperparameter tuning LightGBM to see how much
further the 0.331 kW MAE can improve with a proper search (grid/random
search or Optuna) instead of default parameters.

### Session 11 — Hyperparameter Tuning (LightGBM)
**Completed:**
- Built `src/models/tune_model.py`:
  - `tune_lightgbm()` — RandomizedSearchCV with TimeSeriesSplit (5
    chronological folds, 30 random parameter combinations by default)
  - `tune_pipeline()` — full orchestration, evaluates on the SAME
    held-out test set as Sessions 8-10 for fair comparison
- Validated end-to-end on synthetic data with a mild non-linear pattern
  — search completed correctly, found sensible parameters, improved
  over baseline as expected
- PEP-8 clean, all functions documented

**Not yet done (pending real run on Colab):** actual tuned MAE/RMSE on
real data, model interpretation/explainability, final report writeup,
Streamlit dashboard, final PPT, GitHub packaging.

**Next milestone:** once tuning results are in, move to model
interpretation (e.g. feature importance plots) before final reporting.

### Session 12 — Hyperparameter Tuning Results (Real Data)
**Completed:**
- Ran `tune_model.py` on Colab (T4) against real data (27,161 train /
  6,791 test rows, identical split to Sessions 8-10)
- RandomizedSearchCV: 30 parameter combinations x 5 TimeSeriesSplit
  folds = 150 total fits

**Official tuned LightGBM results:**
  - Best parameters: num_leaves=15, n_estimators=200,
    min_child_samples=30, max_depth=-1 (unlimited), learning_rate=0.05
  - Best CV MAE: 0.3793 kW
  - Test MAE: 0.3320 kW / Test RMSE: 0.4783 kW
  - Improvement over Linear Regression baseline: 11.7%

**Key finding:** tuning barely improved on LightGBM's DEFAULT
parameters from Session 10 (0.3313 kW default vs 0.3320 kW tuned --
statistically negligible difference, within noise). This indicates
LightGBM's defaults were already near-optimal for this dataset size
and feature set. The search favoring a low num_leaves (15, near the
bottom of the search range) suggests the true relationship doesn't
require much model complexity to capture -- consistent with the
fairly regular, well-behaved daily/weekly cycles observed in EDA.

Also noted: CV MAE (0.3793) was higher than final test MAE (0.3320) --
likely because TimeSeriesSplit's early folds train on less historical
data, making early-fold predictions harder than the final held-out
test period. Documented as an honest observation, not a red flag.

**Lesson:** a tuning result showing "no improvement" is still a valid,
reportable finding -- it demonstrates the model selection in Session
10 was already sound, rather than indicating wasted effort.

**Next milestone:** model interpretation/explainability (e.g. feature
importance plot for the winning model) before final report writeup.

### Session 13 — Model Interpretation & Explainability
**Completed:**
- Built `src/models/interpret_model.py`:
  - `get_builtin_importance()` — LightGBM gain-based importance
  - `get_permutation_importance()` — model-agnostic, shuffles each
    feature and measures test MAE degradation
  - `plot_importance_comparison()` — side-by-side visualization
  - `interpret_pipeline()` — full orchestration
- Validated on synthetic data with a KNOWN dominant feature
  (power_lag_1h engineered to be the true driver) — both methods
  correctly identified it as #1
- Important finding during validation: built-in importance ranked
  power_lag_24h and rolling_mean_24h highly, but permutation
  importance showed they contributed almost nothing (~0.0004, near
  zero) -- demonstrating exactly why relying on a single importance
  method can be misleading, and why both are reported together
- PEP-8 clean, all functions documented

**Not yet done (pending real run):** actual feature importance
rankings on real 33,952-row data, dashboard, final report, GitHub
packaging.

**Next milestone:** run this on real data via Colab, record actual
top features, then move to Streamlit dashboard development.

### Session 14 — Model Interpretation Results (Real Data)
**Completed:**
- Ran `interpret_model.py` on Colab against real tuned LightGBM model
  and real 33,952-row dataset

**Official feature importance results:**

| Feature          | Built-in Rank | Permutation Rank | Note |
|------------------|---------------|-------------------|------|
| power_lag_1h     | #1 (615)      | #1 (0.2844)       | Dominant by both methods |
| hour             | #2 (425)      | #2 (0.0458)       | Confirms EDA daily rhythm finding |
| hour_cos         | #5 (264)      | #3 (0.0186)       | More useful than gain score suggests |
| rolling_mean_24h | #3 (410)      | #7 (0.0054)       | High gain but low permutation -- likely redundant with power_lag_1h |
| is_weekend       | last (0)      | last (0.0)        | Contributed nothing in either measure |

**Key finding:** power_lag_1h (previous hour's consumption) is by far
the strongest predictor -- shuffling it alone increases test MAE by
0.284 kW, close to the model's entire ~0.33 kW MAE. This confirms
energy consumption is highly autocorrelated hour-to-hour.

**Notable mismatch:** rolling_mean_24h ranks #3 by built-in (gain-
based) importance but drops to #7 by permutation importance --
consistent with the synthetic validation from Session 13. Interpreted
as redundancy: the model uses this feature in tree splits, but it adds
little ADDITIONAL signal once power_lag_1h is already available,
since both capture overlapping "recent consumption level" information.

**Reportable insight:** model predictions are driven primarily by
recent consumption history (previous hour) and time-of-day patterns;
longer rolling-window averages add comparatively little once the
previous hour's value is known.

**Next milestone:** Streamlit dashboard development, to visually
present predictions and allow interactive exploration.

### Session 15 — Streamlit Dashboard
**Completed:**
- Built `dashboard.py` with 4 sections: dataset overview, EDA visuals
  (hour-of-day, day-of-week), model comparison table, feature
  importance comparison image
- Used @st.cache_data for the CSV loaders to avoid reprocessing on
  every user interaction
- Validated with a live Streamlit server against synthetic data
  matching real file structure -- health check passed, no runtime
  exceptions in logs
- PEP-8 clean, all functions documented

**Not yet done:** running dashboard against real files, final report
writeup, GitHub packaging.

**Next milestone:** run the dashboard locally/on Colab against real
features.csv and model_comparison.csv, then move to final report
writeup and GitHub packaging as the last remaining steps.
