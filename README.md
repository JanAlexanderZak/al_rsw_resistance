# Experimental and Machine Learning Investigation of Dynamic Resistance in Aluminum Resistance Spot Welding for the Body-in-White

Companion code for:

> Zak, J.A., Fezer, A. & Weissenfels, C. (2025). Experimental and machine learning investigation of dynamic resistance in aluminum resistance spot welding for the body-in-white. *Welding in the World*. https://doi.org/10.1007/s40194-025-02110-6

## Overview

This study investigates the dynamic electrical resistance **r** during resistance spot welding (RSW) of aluminum alloys EN AW-5182 (AL5) and EN AW-6014 (AL6) for automotive body-in-white applications. Based on 91,080 weld spots from a full factorial experiment, two ML approaches are used:

1. **Symbolic regression** (PySR) discovers an interpretable formula for the initial contact resistance decay during preheating. The best-fit equation captures a rapid increase proportional to *t*^2 followed by an exponential decay *e*^(-*t*).

2. **XGBoost + SHAP** predicts the pre-upslope resistance at *t* = 400 ms from aggregated process/material features (138 data points), and interprets feature contributions via Shapley values. Material thickness and electrode force are the dominant factors.

## Project Structure

```
src/
  train_pysr.py        # Symbolic regression on time-series resistance data
  get_shap_values.py   # XGBoost model with SHAP dependence plots
  main.py              # Entry point (placeholder)
  data/                # Parquet data files (not tracked)
  plots/               # Generated SHAP dependence plots
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Usage

```bash
python src/train_pysr.py         # Run symbolic regression (requires Julia backend)
python src/get_shap_values.py    # Train XGBoost and generate SHAP plots
```

## Variable Glossary

### Target Variables

| Variable | Description | Unit | Used in |
|----------|-------------|------|---------|
| `r_400` | Dynamic electrical resistance at *t* = 400 ms (scaled target for symbolic regression) | μΩ | `train_pysr.py` |
| `r_p400` | Pre-upslope resistance at *t* = 400 ms (target for XGBoost) | μΩ | `get_shap_values.py` |

### Feature Variables

| Variable | Description | Unit | Used in |
|----------|-------------|------|---------|
| `force_max` | Maximum electrode force applied during welding | kN | `get_shap_values.py` |
| `sheets_thk` | Combined thickness of the sheet stack | mm | `get_shap_values.py` |
| `alloy_type` | Aluminum alloy type (EN AW-5182 / EN AW-6014) | – | `get_shap_values.py` |
| `supplier_type` | Material supplier identifier | – | `get_shap_values.py` |
| `sheet_1_mat_id` | Material identifier for sheet 1 | – | `get_shap_values.py` |
| `sheet_2_mat_id` | Material identifier for sheet 2 | – | `get_shap_values.py` |
| `cap_thk` | Electrode cap thickness | mm | `get_shap_values.py` |
| `rho_e` | Specific electrical resistance of the sheet material | Ωm | `get_shap_values.py` |

> Features used in `train_pysr.py` are all columns of `data_pysr.parquet` except the target `r_400`. The exact feature set depends on the data file.

## Data

Data files (`data_pysr.parquet`, `data_xgboost.parquet`) are excluded from version control. Available on reasonable request from the corresponding author.
