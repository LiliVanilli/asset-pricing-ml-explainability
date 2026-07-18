# Explainability in Machine Learning for Asset Pricing
### Consistency of Economic Interpretations Across Models

Seminar paper — KIT (Karlsruhe Institute of Technology), 2026  
Author: Luisa Faust | Supervisors: Sebastian Bell, Abdolreza Nazemi

---

## Research Question

> *Do different machine learning models and explanation methods lead to consistent economic interpretations of the drivers of returns in asset pricing?*

---

## Repository Structure

```
.
├── config.py                        # Central config: paths, features, hyperparameters
├── requirements.txt
├── run_training.py                  # One-shot training + evaluation script (all models)
├── setup_env.sh                     # Convenience script for environment setup
├── mlflow.db                        # MLflow experiment tracking database (SQLite)
│
├── src/
│   ├── data/
│   │   ├── loader.py                # Load and validate the raw dataset
│   │   ├── preprocessing.py         # Cross-sectional winsorization, imputation, z-scoring
│   │   └── build_preprocessed.py   # Saves train/val/test CSVs to data/processed/
│   ├── models/
│   │   ├── linear.py                # OLS, LASSO
│   │   ├── tree_based.py            # Random Forest, XGBoost
│   │   └── ebm.py                   # Explainable Boosting Machine (InterpretML)
│   ├── evaluation/
│   │   └── metrics.py               # OOS-R², IC, IC-IR, Sharpe, Direction Accuracy
│   ├── training/
│   │   └── experiment.py            # MLflow setup + Optuna tuning (RF, XGB, EBM, LASSO)
│   └── explainability/
│       ├── shap_analysis.py         # SHAP values via TreeExplainer
│       ├── pdp_analysis.py          # Partial Dependence Plots
│       └── comparison.py            # Rank correlations, shape function comparison
│
├── notebooks/
│   └── main_analysis.ipynb          # Executed notebook with all results and plots
│
├── models/                          # Trained model files (joblib, cached for fast re-runs)
│   ├── ols.joblib
│   ├── lasso.joblib
│   ├── rf.joblib
│   ├── xgb.joblib
│   └── ebm.joblib
│
├── results/
│   ├── figures/                     # All plots (PDF): SHAP, PDP, EBM shapes, comparison
│   └── tables/                      # model_comparison.csv, consistency_report.csv
│
├── scripts/
│   └── log_artifacts_to_mlflow.py  # Re-logs artifacts/metrics to MLflow after training
│
└── data/
    └── processed/
        └── .gitkeep                 # Place train/val/test CSVs here (not tracked)
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Data

The dataset follows [Gu et al. (2020)](https://doi.org/10.1093/rfs/hhaa009): ~2 million monthly observations for U.S. equities (NYSE, AMEX, NASDAQ) from 1976–2000, 94 firm characteristics, target = monthly excess return.

The raw file (`data_76_00.csv`) is **not tracked** due to size. Place it at `data/data_76_00.csv`, then run:

```bash
python src/data/build_preprocessed.py
```

This saves `train.csv`, `val.csv`, `test.csv` to `data/processed/`.

| Split | Period | Observations |
|-------|--------|-------------|
| Training | 1976–1987 | 794,825 |
| Validation | 1988–1993 | 494,847 |
| Test | 1994–2000 | 712,678 |

Fixed chronological holdout — no expanding window, no look-ahead bias.

---

## Running the Analysis

**Notebook** (full analysis with all results — models are pre-trained and cached):

```bash
jupyter lab notebooks/main_analysis.ipynb
```

The notebook loads trained models from `models/` (cached via joblib) so it completes in ~15 minutes without re-training. To re-train from scratch, delete the `models/` folder first.

**Training script** (trains all models, saves tables and figures to `results/`):

```bash
python run_training.py
```

---

## Experiment Tracking (MLflow)

All model runs, hyperparameter trials and evaluation metrics are tracked in `mlflow.db` (included in this repository).

**View the MLflow UI locally — no account needed:**

```bash
# 1. Install MLflow (if not already installed)
pip install mlflow

# 2. Start the UI
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# 3. Open in browser
#    http://localhost:5000
```

The UI shows:
- All 5 models (OLS, LASSO, Random Forest, XGBoost, EBM) with test-set metrics
- Hyperparameter search: 15 Optuna trials for RF and XGBoost, 6-config grid for EBM
- Per-run artifacts: trained model files, all figures, comparison tables
- Metrics logged: OOS-R², IC, IC-IR, Sharpe ratio, Direction Accuracy

| Model | Test OOS-R² | IC | IC-IR | Sharpe | Dir. Acc. |
|-------|------------|-----|-------|--------|-----------|
| LASSO | +0.33% | 0.0495 | 2.50 | 2.97 | 49.94% |
| OLS | +0.33% | 0.0495 | 2.51 | 2.96 | 49.95% |
| EBM | +0.24% | 0.0622 | 4.17 | 1.72 | 51.17% |
| Random Forest | +0.10% | 0.0257 | 1.89 | 0.85 | 48.05% |
| XGBoost | −0.11% | 0.0238 | 1.68 | 0.04 | 47.52% |

---

## References

- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *Review of Financial Studies*, 33(5), 2223–2273.
- Lou, Y., Caruana, R., & Gehrke, J. (2012). Intelligible Models for Classification and Regression. *KDD*.
- Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
- Bell, S., Kakhbod, A., Lettau, M., & Nazemi, A. (2024). Glass Box Machine Learning and Corporate Bond Returns. *NBER Working Paper 33320*.
