# Explainability in Machine Learning for Asset Pricing
### Consistency of Economic Interpretations Across Models

Seminar paper — KIT (Karlsruhe Institute of Technology), 2026  
Author: Luisa Faust | Supervisor: Sebastian Bell

---

## Research Question

> *Do different machine learning models and explanation methods lead to consistent economic interpretations of the drivers of returns in asset pricing?*

---

## Repository Structure

```
.
├── config.py                        # Central config: paths, features, hyperparameters
├── run_training.py                  # One-shot training + evaluation script
├── requirements.txt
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
│   │   └── metrics.py               # OOS R², comparison tables
│   └── explainability/
│       ├── shap_analysis.py         # SHAP values via TreeExplainer
│       ├── pdp_analysis.py          # Partial Dependence Plots
│       └── comparison.py            # Rank correlations, shape function comparison
│
├── notebooks/
│   └── main_analysis.ipynb          # Full analysis with all results and plots
│
└── data/
    ├── .gitkeep
    └── processed/
        └── .gitkeep                 # Place preprocessed splits here (not tracked)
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

**Notebook** (full analysis with explainability results):

```bash
jupyter lab notebooks/main_analysis.ipynb
```

**Training script** (trains all models, saves tables and figures to `results/`):

```bash
python run_training.py
```

All output figures and tables are reproduced from scratch. Re-running EBM and RF training on the full dataset takes several hours.

---

## References

- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *Review of Financial Studies*, 33(5), 2223–2273.
- Lou, Y., Caruana, R., & Gehrke, J. (2012). Intelligible Models for Classification and Regression. *KDD*.
- Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
- Bell, S., Kakhbod, A., Lettau, M., & Nazemi, A. (2024). Glass Box Machine Learning and Corporate Bond Returns. *NBER Working Paper 33320*.
