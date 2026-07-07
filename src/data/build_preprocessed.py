"""
src/data/build_preprocessed.py
================================
Memory-efficient one-time preprocessing script.

Reads data_76_00.csv, applies the full Gu et al. (2020) pipeline
and writes three CSV files:

    data/processed/train.csv
    data/processed/val.csv
    data/processed/test.csv

Run once before any model training:
    python src/data/build_preprocessed.py

─────────────────────────────────────────────────────────────────
Correct methodology (Gu et al. 2020, Section II.B):

Cross-sectional preprocessing is applied WITHIN each calendar month
across the full sample. This does NOT introduce look-ahead bias:
each month only uses the cross-sectional distribution of THAT month.
The time-series split into train/val/test happens AFTER normalisation.

Pipeline per month t:
  1. Winsorise  at 1st / 99th cross-sectional percentile
  2. Impute     missing values with cross-sectional median
  3. Standardise to zero mean / unit variance cross-sectionally
─────────────────────────────────────────────────────────────────
"""

import sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2]))
import config

# ── Settings ──────────────────────────────────────────────────────────────
LO, HI = config.WINSORIZE_LIMITS   # 0.01, 0.99


def _dtype_map(cols):
    """float32 for all feature columns → halves memory vs float64."""
    feats = set(config.ALL_FEATURES)
    return {c: "float32" for c in cols if c in feats}


def load_data(path=config.DATA_FILE):
    print("[build] Reading CSV (float32 features) …")
    t0 = time.time()
    header = pd.read_csv(path, nrows=0).columns.tolist()
    df = pd.read_csv(path, dtype=_dtype_map(header), parse_dates=[config.DATE_COL])
    df = df.dropna(subset=[config.TARGET_COL])
    df = df.sort_values([config.DATE_COL, config.FIRM_ID_COL]).reset_index(drop=True)
    mb = df.memory_usage(deep=True).sum() / 1e6
    print(f"[build] {len(df):,} rows  {mb:.0f} MB  {time.time()-t0:.1f}s")
    return df


def normalise_cross_sectional(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """
    Apply winsorise → impute → standardise to each calendar month's
    cross-section, across the entire sample.

    All operations modify df in-place (on the feature columns) to
    keep peak memory low.
    """
    date_col = config.DATE_COL
    dates    = df[date_col].unique()
    n_dates  = len(dates)
    print(f"[build] Cross-sectional normalisation over {n_dates} months …")

    t0 = time.time()
    for i, d in enumerate(dates):
        idx = df.index[df[date_col] == d]
        X   = df.loc[idx, features].values.astype("float64")  # (n_firms, n_feats)

        # 1. Winsorise
        lo = np.nanpercentile(X, LO * 100, axis=0)
        hi = np.nanpercentile(X, HI * 100, axis=0)
        X  = np.clip(X, lo, hi)

        # 2. Impute with cross-sectional median
        col_medians = np.nanmedian(X, axis=0)
        nan_mask    = np.isnan(X)
        X[nan_mask] = np.take(col_medians, np.where(nan_mask)[1])
        # Any feature with all-NaN in this month → fill 0
        X = np.nan_to_num(X, nan=0.0)

        # 3. Standardise (z-score)
        col_means = X.mean(axis=0)
        col_stds  = X.std(axis=0)
        col_stds[col_stds == 0] = 1.0
        X = (X - col_means) / col_stds

        df.loc[idx, features] = X.astype("float32")

        if (i + 1) % 50 == 0 or i == n_dates - 1:
            elapsed = time.time() - t0
            eta     = elapsed / (i + 1) * (n_dates - i - 1)
            print(f"  {i+1}/{n_dates} months done  |  "
                  f"elapsed={elapsed:.0f}s  eta={eta:.0f}s")

    nan_total = df[features].isnull().sum().sum()
    print(f"[build] Normalisation done. NaN remaining: {nan_total}")
    return df


def split_and_save(df: pd.DataFrame, features: list):
    years = df[config.DATE_COL].dt.year
    splits = {
        "train": df[years <= config.TRAIN_END_YEAR],
        "val":   df[(years > config.TRAIN_END_YEAR) & (years <= config.VAL_END_YEAR)],
        "test":  df[years > config.VAL_END_YEAR],
    }

    config.DATA_PROC.mkdir(parents=True, exist_ok=True)
    keep_cols = [config.FIRM_ID_COL, config.DATE_COL,
                 config.TARGET_COL, config.INDUSTRY_COL] + features

    for name, split_df in splits.items():
        out_path = config.DATA_PROC / f"{name}.csv"
        split_df[keep_cols].to_csv(out_path, index=False)
        print(f"[build] {name}.csv → {len(split_df):,} rows  saved to {out_path}")


def main():
    t_total = time.time()

    df       = load_data()
    features = [f for f in config.ALL_FEATURES if f in df.columns]
    print(f"[build] Features: {len(features)}")

    df = normalise_cross_sectional(df, features)
    split_and_save(df, features)

    print(f"\n[build] ✓ Finished in {time.time()-t_total:.0f}s total")


if __name__ == "__main__":
    main()
