# Environment Setup — Smart Energy Consumption Prediction

## Why venv (not conda/poetry)

This project uses Python's built-in `venv` module. It's the right tool here because:
- No non-Python dependencies (no CUDA, no system libraries) → conda's main advantage doesn't apply
- This is a coursework project, not a published package → poetry's packaging features are unnecessary overhead
- `venv` ships with Python 3.3+, so there's nothing extra to install

## Setup steps

### 1. Create the virtual environment
```bash
cd smart_energy
python3 -m venv .venv
```

### 2. Activate it
```bash
# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```
Your terminal prompt should now show `(.venv)` at the start.

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify installation
```bash
python -c "import pandas, numpy, sklearn, tensorflow; print('All core libraries OK')"
```

### 5. Register the environment as a Jupyter kernel (optional but recommended)
This lets you select this exact environment inside Jupyter notebooks.
```bash
python -m ipykernel install --user --name=smart_energy --display-name="Smart Energy (venv)"
```

## Running the dataset loader
```bash
# From the project root, with .venv activated:
python -m src.data.dataset_loader
```
This will download the UCI dataset (cached after first run) and print the
full diagnostic report (shape, missing values, descriptive stats).

## Deactivating
```bash
deactivate
```

## Why each major dependency is pinned

| Package        | Why pinned this way                                          |
|-----------------|---------------------------------------------------------------|
| pandas>=2.0     | Needed for modern `.convert_dtypes()` and performance fixes   |
| numpy<2.0       | TensorFlow 2.13 is not yet compatible with NumPy 2.x          |
| scikit-learn    | Stable API for regression/clustering, used in modeling phase  |
| tensorflow      | For LSTM-based sequence models, later phase                   |
| jupyter         | For the EDA notebook in `notebooks/`                          |
