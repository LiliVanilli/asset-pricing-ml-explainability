"""
src/data/loader.py
==================
Loads the Gu et al. (2020) equity panel dataset (data_76_00.csv).

Dataset specifics:
  - ~2M observations, 98 columns
  - Columns: PERMNO, dates, retexc, [94 features], sic2
  - Monthly frequency, 1976-01 – 2000-12
  - Lags already applied; retexc is the prediction target
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List
import sys

sys.path.insert(0, str(Path(__file__).parents[2]))
import config


def load_raw_data(filepath: Optional[Path] = None) -> pd.DataFrame:
    """
    Load data_76_00.csv and parse the date column.

    Returns
    -------
    pd.DataFrame  with dates as datetime, sorted by (dates, PERMNO).
    """
    path = Path(filepath or config.DATA_FILE)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    print(f"[loader] Reading {path.name} …")
    df = pd.read_csv(
        path,
        dtype={config.FIRM_ID_COL: int},
        parse_dates=[config.DATE_COL],
    )
    df = df.sort_values([config.DATE_COL, config.FIRM_ID_COL]).reset_index(drop=True)
    print(f"[loader] Loaded {len(df):,} rows × {df.shape[1]} columns  "
          f"| {df[config.DATE_COL].dt.year.min()}–{df[config.DATE_COL].dt.year.max()}"
          f"  |  {df[config.FIRM_ID_COL].nunique():,} firms")
    return df


def filter_universe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standard sample filters following Gu et al. (2020):
      1. Drop observations with missing excess return (target).
      2. Keep only NYSE/AMEX/NASDAQ ordinary common shares.
         (The dataset from the seminar is already pre-filtered, so we
          only apply filter 1 here. Add further filters if needed.)
    """
    initial = len(df)
    df = df.dropna(subset=[config.TARGET_COL])
    dropped = initial - len(df)
    print(f"[loader] Universe filter: {initial:,} → {len(df):,} obs  "
          f"({dropped:,} dropped due to missing retexc)")
    return df.reset_index(drop=True)


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Return the 94 feature columns that are present in the DataFrame.
    Warns about anything in config.ALL_FEATURES missing from the data.
    """
    present = [c for c in config.ALL_FEATURES if c in df.columns]
    missing = [c for c in config.ALL_FEATURES if c not in df.columns]
    if missing:
        print(f"[loader] WARNING – features defined in config but absent in data: {missing}")
    print(f"[loader] Feature columns confirmed: {len(present)} / {len(config.ALL_FEATURES)}")
    return present


def load_dataset(filepath: Optional[Path] = None) -> pd.DataFrame:
    """
    Full load pipeline:  read CSV → parse dates → filter → validate.

    Returns
    -------
    pd.DataFrame  ready for src.data.preprocessing.preprocess()
    """
    df = load_raw_data(filepath)
    df = filter_universe(df)
    features = get_feature_columns(df)

    # Sanity checks
    assert config.TARGET_COL  in df.columns, f"Target '{config.TARGET_COL}' missing."
    assert config.DATE_COL    in df.columns, f"Date column '{config.DATE_COL}' missing."
    assert config.FIRM_ID_COL in df.columns, f"Firm ID '{config.FIRM_ID_COL}' missing."
    assert len(features) > 0,                "No feature columns found!"

    print(f"\n[loader] Dataset ready:")
    print(f"  Rows      : {len(df):,}")
    print(f"  Months    : {df[config.DATE_COL].nunique()} "
          f"({df[config.DATE_COL].min().strftime('%Y-%m')} – "
          f"{df[config.DATE_COL].max().strftime('%Y-%m')})")
    print(f"  Firms     : {df[config.FIRM_ID_COL].nunique():,}")
    print(f"  Features  : {len(features)}")
    print(f"  Target    : {config.TARGET_COL}  "
          f"(mean={df[config.TARGET_COL].mean():.4f}, "
          f"std={df[config.TARGET_COL].std():.4f})")
    return df


# ── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_dataset()
    print(df[[config.FIRM_ID_COL, config.DATE_COL,
               config.TARGET_COL] + config.PRICE_FEATURES[:3]].head())
