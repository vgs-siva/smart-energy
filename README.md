# Smart Energy Consumption Prediction Using AI Models

PBL project (Jul–Sep 2026) — B.E. CSE (AI & ML), Chennai Institute of Technology.

## Objective
Predict household energy consumption using AI/ML models trained on the
UCI Household Electric Power Consumption dataset.

## Project structure
```
smart_energy/
├── data/
│   ├── raw/          # original, untouched UCI download
│   ├── interim/       # partially processed data
│   └── processed/     # final, model-ready datasets
├── notebooks/          # exploratory analysis only
├── src/                # production code (importable package)
│   ├── data/            # data loading scripts
│   ├── features/        # feature engineering (upcoming phase)
│   ├── models/           # training/evaluation (upcoming phase)
│   └── utils/            # shared helpers
├── models/              # saved trained model artifacts
├── reports/figures/      # exported plots for report/presentation
├── requirements.txt
└── ENVIRONMENT_SETUP.md
```

## Setup
See `ENVIRONMENT_SETUP.md` for full instructions. Quick start:
```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.data.dataset_loader
```

## Dataset
**UCI Household Electric Power Consumption** — chosen over PJM Hourly
(too narrow/univariate) and ASHRAE (too much infra overhead for a
learning project). ~2M rows, 1-minute granularity, 7 features including
3 sub-metering channels. See project documentation for full rationale.

## Status
- [x] Dataset selection
- [x] Folder structure
- [x] Environment setup
- [ ] Data preprocessing & cleaning (next session)
- [ ] EDA
- [ ] Feature engineering
- [ ] Model training
- [ ] Evaluation
