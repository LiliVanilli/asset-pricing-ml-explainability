"""
config.py
=========
Central configuration for:
  "Explainability in Machine Learning for Asset Pricing –
   Consistency of Economic Interpretations Across Models"
   (Luisa Faust, March 2026)

Dataset: Gu et al. (2020) replication dataset
  - Monthly equity panel, 1976-01 – 2000-12
  - 22,028 unique firms (PERMNO), 300 months, ~2M observations
  - 94 firm characteristics as features, excess return as target

All paths, hyperparameter grids and experiment settings live here.
Change this file instead of touching the individual modules.
"""

from pathlib import Path

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent
DATA_DIR      = BASE_DIR / "data"
DATA_RAW      = DATA_DIR / "raw"
DATA_PROC     = DATA_DIR / "processed"
RESULTS_DIR   = BASE_DIR / "results"
FIGURES_DIR   = RESULTS_DIR / "figures"
TABLES_DIR    = RESULTS_DIR / "tables"
MODELS_DIR    = BASE_DIR / "models"

# ─────────────────────────────────────────────
# Data settings
# ─────────────────────────────────────────────
DATA_FILE     = DATA_DIR / "data_76_00.csv"

# Column identifiers
TARGET_COL    = "retexc"     # monthly excess return (already lagged in dataset)
DATE_COL      = "dates"      # month-end date strings, e.g. "1986-02-28"
FIRM_ID_COL   = "PERMNO"     # firm identifier
INDUSTRY_COL  = "sic2"       # 2-digit SIC code (used for subgroup analysis)

# ─────────────────────────────────────────────
# Feature groups
# (Gu et al. 2020, Table A.6 – all 94 characteristics)
# ─────────────────────────────────────────────

# Price / momentum / market microstructure  (CRSP)
PRICE_FEATURES = [
    "mvel1",       # market equity (size)
    "beta",        # market beta
    "betasq",      # beta squared
    "chmom",       # change in 6-month momentum
    "dolvol",      # dollar trading volume
    "idiovol",     # idiosyncratic return volatility
    "indmom",      # industry momentum
    "mom1m",       # 1-month momentum
    "mom6m",       # 6-month momentum
    "mom12m",      # 12-month momentum
    "mom36m",      # 36-month momentum
    "pricedelay",  # price delay
    "turn",        # share turnover
    "baspread",    # bid-ask spread
    "ill",         # Amihud illiquidity
    "maxret",      # maximum daily return
    "retvol",      # return volatility
    "std_dolvol",  # volatility of dollar volume
    "std_turn",    # volatility of share turnover
    "zerotrade",   # zero-trading days
]

# Fundamental / accounting  (Compustat)
FUNDAMENTAL_FEATURES = [
    "absacc",          # absolute accruals
    "acc",             # working capital accruals
    "age",             # # years since first Compustat coverage
    "agr",             # asset growth
    "bm",              # book-to-market
    "bm_ia",           # industry-adjusted book-to-market
    "cashdebt",        # cash flow to debt
    "cashpr",          # cash productivity
    "cfp",             # cash flow to price ratio
    "cfp_ia",          # industry-adjusted cash flow to price ratio
    "chatoia",         # industry-adjusted change in asset turnover
    "chcsho",          # change in shares outstanding
    "chempia",         # industry-adjusted change in employees
    "chinv",           # change in inventory
    "chpmia",          # industry-adjusted change in profit margin
    "convind",         # convertible debt indicator
    "currat",          # current ratio
    "depr",            # depreciation / PP&E
    "divi",            # dividend initiation
    "divo",            # dividend omission
    "dy",              # dividend yield
    "egr",             # growth in common shareholder equity
    "ep",              # earnings to price ratio
    "gma",             # gross profitability
    "grcapx",          # growth in capital expenditures
    "grltnoa",         # growth in long-term net operating assets
    "herf",            # industry sales concentration
    "hire",            # employee growth rate
    "invest",          # capital expenditures and inventory
    "lev",             # leverage
    "lgr",             # growth in long-term debt
    "mve_ia",          # industry-adjusted size
    "operprof",        # operating profitability
    "orgcap",          # organizational capital
    "pchcapx_ia",      # industry-adjusted % change in capital expenditures
    "pchcurrat",       # % change in current ratio
    "pchdepr",         # % change in depreciation
    "pchgm_pchsale",   # % change in gross margin - % change in sales
    "pchquick",        # % change in quick ratio
    "pchsale_pchinvt", # % change in sales - % change in inventory
    "pchsale_pchrect", # % change in sales - % change in A/R
    "pchsale_pchxsga", # % change in sales - % change in SG&A
    "pchsaleinv",      # % change in sales-to-inventory
    "pctacc",          # percent accruals
    "ps",              # financial statements score
    "quick",           # quick ratio
    "rd",              # R&D increase
    "rd_mve",          # R&D to market cap
    "rd_sale",         # R&D to sales
    "realestate",      # real estate holdings
    "roic",            # return on invested capital
    "salecash",        # sales to cash
    "saleinv",         # sales to inventory
    "salerec",         # sales to receivables
    "secured",         # secured debt indicator
    "securedind",      # secured debt indicator (binary)
    "sgr",             # sales growth rate
    "sin",             # sin stocks indicator
    "sp",              # sales to price ratio
    "tang",            # debt capacity / firm tangibility
    "tb",              # tax income to book income
]

# Earnings quality / earnings surprises  (Compustat + CRSP)
EARNINGS_FEATURES = [
    "aeavol",   # abnormal earnings announcement volume
    "cash",     # cash holdings
    "chtx",     # change in tax expense
    "cinvest",  # corporate investment
    "ear",      # earnings announcement return
    "nincr",    # number of earnings increases
    "roaq",     # return on assets (quarterly)
    "roavol",   # earnings volatility
    "roeq",     # return on equity
    "rsup",     # revenue surprise
    "stdacc",   # accrual volatility
    "stdcf",    # cash flow volatility
    "ms",       # financial statement score (Mohanram)
]

# All 94 features combined (order matches dataset columns)
ALL_FEATURES = PRICE_FEATURES + FUNDAMENTAL_FEATURES + EARNINGS_FEATURES

# ─────────────────────────────────────────────
# Train / Validation / Test split
# ─────────────────────────────────────────────
# Chronological holdout split (single fixed cut, NOT an expanding window).
# Gu et al. (2020) retrain annually on an expanding window; we use a simpler
# fixed split as is common in seminar-paper replications.
# Full sample: 1976-01 – 2000-12  (25 years, 300 months, ~2 M obs.)
#
#   Training  : 1976 – 1987  (12 years, ~39.7 % of observations)
#   Validation: 1988 – 1993  ( 6 years, ~24.7 % of observations)
#   Test      : 1994 – 2000  ( 7 years, ~35.6 % of observations)
#
TRAIN_END_YEAR = 1987
VAL_END_YEAR   = 1993
# Everything after 1993 → test set

# ─────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────
WINSORIZE_LIMITS   = (0.01, 0.99)   # 1 % / 99 % winsorization
STANDARDIZE        = True            # z-score standardization (cross-sectional)
IMPUTATION_METHOD  = "cross_sectional_median"  # options: mean | median | cross_sectional_median

# ─────────────────────────────────────────────
# Model hyperparameter grids (for CV tuning)
# ─────────────────────────────────────────────
LASSO_ALPHAS = [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0]  # 1e-5 added: best α=1e-4 in first run, lower bound needed

RF_PARAM_GRID = {
    "n_estimators":   [200, 500],
    "max_depth":      [3, 5, 10, None],
    "max_features":   [0.3, 0.5, "sqrt"],
    "min_samples_leaf": [5, 20, 50],
}

XGB_PARAM_GRID = {
    "n_estimators":    [200, 500],
    "max_depth":       [3, 5, 6],
    "learning_rate":   [0.01, 0.05, 0.1],
    "subsample":       [0.7, 1.0],
    "colsample_bytree":[0.7, 1.0],
    "reg_lambda":      [1, 5],
}

# Binary / very sparse indicator features that should NOT be standardised
# (values are 0 or 1; after cross-sectional z-scoring they map to ≈{-0.14, +7}
#  which creates a spike artefact in EBM shape functions).
# Used in EBMModel to set feature_types='nominal' for these columns.
BINARY_FEATURES = ["divo", "divi", "convind", "securedind", "rd", "sin"]

EBM_PARAM_GRID = {
    "max_bins":           [128],
    "interactions":       [0],        # main effects only — cleaner shape functions
    "learning_rate":      [0.01],
    "max_rounds":         [300],
    "min_samples_leaf":   [100],      # large leaf: prevents overfit on rare dummies
}

# ─────────────────────────────────────────────
# Explainability settings
# ─────────────────────────────────────────────
SHAP_BACKGROUND_SAMPLES = 500   # number of background samples for KernelSHAP
SHAP_SUBSAMPLE          = 5_000 # rows of X_test used for SHAP importance/summary
                                 # mean |SHAP| converges well at ~5 000; full 700 K is unnecessary
TOP_N_FEATURES           = 20   # how many top features to display in plots
PDP_GRID_RESOLUTION      = 50   # grid points for PDP curves
INTERACTION_PAIRS        = 10   # top interaction pairs to inspect

# ─────────────────────────────────────────────
# Hyperparameter tuning (Optuna)
# ─────────────────────────────────────────────
OPTUNA_TRIALS_RF  = 15   # RF Optuna trials  (~1.5h on this machine)
OPTUNA_TRIALS_XGB = 15   # XGB Optuna trials (~2.5h on this machine)

# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────
RANDOM_STATE = 42

# ─────────────────────────────────────────────
# Plotting style
# ─────────────────────────────────────────────
PLOT_STYLE    = "seaborn-v0_8-whitegrid"
FIGURE_DPI    = 150
FIGURE_FORMAT = "pdf"   # "png" for quick checks, "pdf" for paper
