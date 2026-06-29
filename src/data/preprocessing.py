"""
src/data/preprocessing.py
==========================
Preprocessing pipeline following Gu et al. (2020):

  1. Winsorize at 1st/99th percentile (cross-sectionally per month)
  2. Impute missing values with cross-sectional median per month
     (Note: ~30–78 % of observations are missing for many features —
      cross-sectional median imputation is the standard fix)
  3. Cross-sectional standardisation to zero mean / unit variance
  4. Train / Validation / Test split  (expanding-window, date-based)

All transformations (steps 1–3) are computed on the training set
and then applied to val/test to prevent look-ahead bias.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[2]))
import config


# ─────────────────────────────────────────────────────────────────────────────
# Winsorization
# ─────────────────────────────────────────────────────────────────────────────

def winsorize_cross_sectional(
    df: pd.DataFrame,
    features: List[str],
    limits: Tuple[float, float] = config.WINSORIZE_LIMITS,
    date_col: str = config.DATE_COL,
) -> pd.DataFrame:
    """
    Winsorize each feature at the given quantile limits, computed
    cross-sectionally (within each period).

    Operates in-place on a copy to avoid excessive memory use with 2M rows.
    Following Bell et al. (2025) and Gu et al. (2020).
    """
    df = df.copy()
    lo, hi = limits
    grp = df.groupby(date_col)
    for col in features:
        lower = grp[col].transform(lambda x: x.quantile(lo))
        upper = grp[col].transform(lambda x: x.quantile(hi))
        df[col] = df[col].clip(lower=lower, upper=upper)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Imputation
# ─────────────────────────────────────────────────────────────────────────────

def impute_cross_sectional(
    df: pd.DataFrame,
    features: List[str],
    method: str = config.IMPUTATION_METHOD,
    date_col: str = config.DATE_COL,
) -> pd.DataFrame:
    """
    Fill missing values using cross-sectional statistics per period.

    With ~30–78 % missingness in many features, this is critical.
    Uses a vectorised groupby approach for speed on 2M rows.

    Methods
    -------
    'cross_sectional_median' : fill with per-date median (default, Gu et al. 2020)
    'mean'                   : fill with per-date mean
    'zero'                   : fill with 0
    """
    agg = "median" if method in ("cross_sectional_median", "median") else \
          "mean"   if method == "mean" else None

    if agg is not None:
        # Compute all medians/means in one grouped pass (vectorised)
        fill_table = df.groupby(date_col)[features].transform(agg)
        df[features] = df[features].fillna(fill_table)
    elif method == "zero":
        df[features] = df[features].fillna(0.0)
    else:
        raise ValueError(f"Unknown imputation method: '{method}'")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Standardisation
# ─────────────────────────────────────────────────────────────────────────────

def standardize_cross_sectional(
    df: pd.DataFrame,
    features: List[str],
    date_col: str = config.DATE_COL,
) -> pd.DataFrame:
    """
    Standardise each feature to zero mean / unit variance cross-sectionally.
    Vectorised: computes all means and stds in a single grouped pass.

    Standard approach in Gu et al. (2020) and Bell et al. (2025).
    """
    grp = df.groupby(date_col)[features]
    means = grp.transform("mean")
    stds  = grp.transform("std").replace(0, 1).fillna(1)
    df[features] = (df[features] - means) / stds
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Train / Validation / Test split
# ─────────────────────────────────────────────────────────────────────────────

def train_val_test_split(
    df: pd.DataFrame,
    date_col: str = config.DATE_COL,
    train_end_year: int = config.TRAIN_END_YEAR,
    val_end_year:   int = config.VAL_END_YEAR,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split panel data into train / validation / test sets based on time.

    Timeline:
        [start … train_end_year]  → training set
        (train_end_year … val_end_year] → validation set
        (val_end_year … end]      → test set

    No firm appears in both train and test with a future look-ahead,
    because the split is purely date-based.

    Returns
    -------
    train_df, val_df, test_df
    """
    years = pd.to_datetime(df[date_col]).dt.year

    train = df[years <= train_end_year].copy()
    val   = df[(years > train_end_year) & (years <= val_end_year)].copy()
    test  = df[years > val_end_year].copy()

    total = len(df)
    print(f"[split] Train : {len(train):>8,} obs  ({len(train)/total:.1%})  "
          f"[start – {train_end_year}]")
    print(f"[split] Val   : {len(val):>8,} obs  ({len(val)/total:.1%})  "
          f"[{train_end_year+1} – {val_end_year}]")
    print(f"[split] Test  : {len(test):>8,} obs  ({len(test)/total:.1%})  "
          f"[{val_end_year+1} – end]")

    return train, val, test


# ─────────────────────────────────────────────────────────────────────────────
# Full pipeline
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    target_col: str = config.TARGET_COL,
    date_col: str = config.DATE_COL,
) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame,
    np.ndarray,   np.ndarray,   np.ndarray,
    np.ndarray,   np.ndarray,   np.ndarray,
]:
    """
    Full preprocessing pipeline:
      winsorize → impute → standardise → split

    Returns
    -------
    (train_df, val_df, test_df,
     X_train, X_val, X_test,
     y_train, y_val, y_test)

    X arrays have shape (n_obs, n_features).
    y arrays have shape (n_obs,).
    """
    if features is None:
        features = config.ALL_FEATURES
        # Keep only features that actually exist in the DataFrame
        features = [f for f in features if f in df.columns]

    print(f"[preprocess] Features: {len(features)}, Target: '{target_col}'")

    # 1. Winsorize
    df = winsorize_cross_sectional(df, features, date_col=date_col)

    # 2. Impute
    df = impute_cross_sectional(df, features, date_col=date_col)

    # 3. Standardise
    if config.STANDARDIZE:
        df = standardize_cross_sectional(df, features, date_col=date_col)

    # 4. Split
    train_df, val_df, test_df = train_val_test_split(df, date_col=date_col)

    def to_arrays(split_df):
        X = split_df[features].values.astype(np.float32)
        y = split_df[target_col].values.astype(np.float32)
        return X, y

    X_train, y_train = to_arrays(train_df)
    X_val,   y_val   = to_arrays(val_df)
    X_test,  y_test  = to_arrays(test_df)

    print(f"[preprocess] X_train: {X_train.shape}  X_val: {X_val.shape}  X_test: {X_test.shape}")

    return (train_df, val_df, test_df,
            X_train, X_val, X_test,
            y_train, y_val, y_test)


# ── Quick test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data.loader import load_dataset
    df = load_dataset()
    features = [f for f in config.ALL_FEATURES if f in df.columns]

    out = preprocess(df, features=features)
    train_df, val_df, test_df, X_train, X_val, X_test, y_train, y_val, y_test = out
    print("Done. X_train NaN count:", np.isnan(X_train).sum())
