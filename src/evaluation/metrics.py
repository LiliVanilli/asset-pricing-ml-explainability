"""
src/evaluation/metrics.py
==========================
Evaluation metrics for asset-pricing return prediction.

Primary metric: out-of-sample R²  (Gu et al. 2020, Bell et al. 2025)

    OOS-R² = 1 − [Σ ε²_{i,t}] / [Σ r²_{i,t+1}]

The denominator uses the actual squared returns (not the variance),
which benchmarks against a naïve forecast of zero excess returns.

Additional metrics (all require per-observation dates for monthly grouping):
  IC   — monthly cross-sectional Spearman rank correlation, averaged
  IC-IR — IC / std(IC) across months (measures signal consistency)
  Sharpe — annualised Sharpe ratio of a monthly long-short decile portfolio
  Direction Accuracy — fraction of correct return-sign predictions
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parents[2]))
import config


# ─────────────────────────────────────────────────────────────────────────────
# Core metric
# ─────────────────────────────────────────────────────────────────────────────

def oos_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Out-of-sample R² as defined in Gu et al. (2020) eq. (3):

        R²_OOS = 1 − Σ(y - ŷ)² / Σ y²

    Note: denominator is Σ y²  (not Σ (y − ȳ)²).
    This implicitly benchmarks against a zero forecast.

    Parameters
    ----------
    y_true : actual excess returns
    y_pred : model predictions

    Returns
    -------
    float
    """
    ss_res  = np.sum((y_true - y_pred) ** 2)
    ss_tot  = np.sum(y_true ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Squared Error."""
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


# ─────────────────────────────────────────────────────────────────────────────
# Asset-pricing signal metrics  (require monthly grouping via dates)
# ─────────────────────────────────────────────────────────────────────────────

def _monthly_groups(y_true: np.ndarray, y_pred: np.ndarray,
                    dates: np.ndarray) -> List[tuple]:
    """Return list of (y_true_month, y_pred_month) arrays grouped by month."""
    df = pd.DataFrame({
        "y":    y_true,
        "yhat": y_pred,
        "ym":   pd.to_datetime(dates).to_period("M"),
    })
    return [(g["y"].values, g["yhat"].values)
            for _, g in df.groupby("ym") if len(g) >= 2]


def information_coefficient(y_true: np.ndarray, y_pred: np.ndarray,
                             dates: np.ndarray) -> float:
    """
    Mean monthly cross-sectional Spearman rank correlation (IC).
    Standard signal-quality metric in quantitative finance.
    IC > 0 indicates the model ranks stocks in the right order on average.
    """
    ics = [spearmanr(yt, yp).statistic
           for yt, yp in _monthly_groups(y_true, y_pred, dates)]
    return float(np.nanmean(ics))


def ic_ir(y_true: np.ndarray, y_pred: np.ndarray,
          dates: np.ndarray) -> float:
    """
    Annualised Information Ratio: mean(IC_t) / std(IC_t) × √12.
    Annualisation makes it comparable to the Sharpe ratio and is
    the convention in quantitative finance (e.g. Gu et al. 2020 replication).
    """
    ics = np.array([spearmanr(yt, yp).statistic
                    for yt, yp in _monthly_groups(y_true, y_pred, dates)])
    ics = ics[~np.isnan(ics)]
    if ics.std() == 0:
        return 0.0
    return float(ics.mean() / ics.std() * np.sqrt(12))


def portfolio_sharpe(y_true: np.ndarray, y_pred: np.ndarray,
                     dates: np.ndarray, top_pct: float = 0.1) -> float:
    """
    Annualised Sharpe ratio of a monthly equal-weighted long-short decile portfolio.

    Each month:
      Long  the top    `top_pct` fraction of stocks by predicted return.
      Short the bottom `top_pct` fraction.
      Portfolio return = mean(long returns) − mean(short returns).

    Annualised Sharpe = (mean monthly return / std monthly return) × √12.
    """
    monthly = _monthly_groups(y_true, y_pred, dates)
    port_rets = []
    for yt, yp in monthly:
        n = len(yp)
        k = max(1, int(n * top_pct))
        top_idx = np.argsort(yp)[-k:]
        bot_idx = np.argsort(yp)[:k]
        port_rets.append(yt[top_idx].mean() - yt[bot_idx].mean())

    port_rets = np.array(port_rets)
    if port_rets.std() == 0:
        return 0.0
    return float(port_rets.mean() / port_rets.std() * np.sqrt(12))


def direction_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Fraction of observations where the predicted return sign equals the actual sign.
    50% = random; > 50% = some directional skill.
    """
    return float(np.mean(np.sign(y_pred) == np.sign(y_true)))


def full_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                 dates: np.ndarray) -> Dict[str, float]:
    """
    Compute all five metrics in one call.
    Returns a dict suitable for MLflow logging or table display.
    """
    return {
        "OOS_R2":     oos_r2(y_true, y_pred),
        "IC":         information_coefficient(y_true, y_pred, dates),
        "IC_IR":      ic_ir(y_true, y_pred, dates),
        "Sharpe":     portfolio_sharpe(y_true, y_pred, dates),
        "DirAcc":     direction_accuracy(y_true, y_pred),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Model comparison table
# ─────────────────────────────────────────────────────────────────────────────

def compare_models(
    y_true_val:  np.ndarray,
    y_true_test: np.ndarray,
    predictions: Dict[str, Dict[str, np.ndarray]],
) -> pd.DataFrame:
    """
    Build a summary table of OOS R² (and MSE) for all models.

    Parameters
    ----------
    y_true_val   : validation set targets
    y_true_test  : test set targets
    predictions  : {model_name: {"val": y_pred_val, "test": y_pred_test}}

    Returns
    -------
    pd.DataFrame  with index = model names, columns = metrics
    """
    rows = []
    for name, preds in predictions.items():
        row = {
            "Model":       name,
            "Val OOS-R²":  oos_r2(y_true_val,  preds["val"])  if "val"  in preds else np.nan,
            "Test OOS-R²": oos_r2(y_true_test, preds["test"]) if "test" in preds else np.nan,
            "Test MSE":    mse(y_true_test, preds["test"])     if "test" in preds else np.nan,
            "Test MAE":    mae(y_true_test, preds["test"])     if "test" in preds else np.nan,
        }
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Model")
    df = df.sort_values("Test OOS-R²", ascending=False)
    return df


def save_comparison_table(df: pd.DataFrame, filename: str = "model_comparison.csv") -> Path:
    """Save the comparison table to results/tables/."""
    path = config.TABLES_DIR / filename
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    print(f"[eval] Table saved to {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Temporal OOS R² (rolling / expanding window)
# ─────────────────────────────────────────────────────────────────────────────

def temporal_oos_r2(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates:  np.ndarray,
    freq:   str = "Y",          # "Y" = yearly, "Q" = quarterly
) -> pd.Series:
    """
    Compute OOS R² per time period to see stability over time.

    Parameters
    ----------
    y_true, y_pred : arrays of equal length
    dates          : date array aligned with y_true / y_pred
    freq           : pandas frequency string for grouping

    Returns
    -------
    pd.Series  indexed by period
    """
    df = pd.DataFrame({
        "y":    y_true,
        "yhat": y_pred,
        "date": pd.to_datetime(dates),
    })
    df["period"] = df["date"].dt.to_period(freq)

    results = {}
    for period, grp in df.groupby("period"):
        results[period] = oos_r2(grp["y"].values, grp["yhat"].values)

    return pd.Series(results, name="OOS_R2")


def plot_temporal_r2(
    temporal_dict: Dict[str, pd.Series],
    save: bool = True,
    filename: str = "temporal_oos_r2.pdf",
) -> None:
    """
    Plot temporal OOS R² for multiple models side by side.

    Parameters
    ----------
    temporal_dict : {model_name: pd.Series from temporal_oos_r2()}
    """
    plt.style.use(config.PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(12, 4))

    for name, series in temporal_dict.items():
        ax.plot(series.index.astype(str), series.values, marker="o", label=name, linewidth=1.5)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Out-of-Sample R² over Time", fontsize=13)
    ax.set_xlabel("Period")
    ax.set_ylabel("OOS R²")
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    if save:
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        path = config.FIGURES_DIR / filename
        fig.savefig(path, dpi=config.FIGURE_DPI, format=config.FIGURE_FORMAT)
        print(f"[eval] Figure saved to {path}")
    plt.show()
