"""
src/explainability/shap_analysis.py
=====================================
Post-hoc explainability via SHAP (SHapley Additive exPlanations).

Applied to the black-box models (Random Forest, XGBoost) to approximate:
  - Feature importance (mean |SHAP|)
  - Direction of feature effects (SHAP beeswarm / summary plots)
  - Marginal effects (SHAP dependence plots  ≈ shape functions)

These are then compared against the EBM's intrinsic shape functions
to test consistency of economic interpretations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional, List, Dict
from pathlib import Path
import sys

import shap

sys.path.insert(0, str(Path(__file__).parents[2]))
import config


# ─────────────────────────────────────────────────────────────────────────────
# SHAP value computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_shap_values(
    model,
    X: np.ndarray,
    X_background: Optional[np.ndarray] = None,
    model_type: str = "tree",           # "tree" | "linear" | "kernel"
    n_background: int = config.SHAP_BACKGROUND_SAMPLES,
    feature_names: Optional[List[str]] = None,
    n_shap_samples: Optional[int] = None,  # subsample X before computing SHAP
    random_state: int = config.RANDOM_STATE,
) -> shap.Explanation:
    """
    Compute SHAP values for a fitted model.

    Parameters
    ----------
    model           : fitted sklearn / xgboost model
    X               : feature matrix to explain (typically test set)
    X_background    : background dataset (required for KernelSHAP)
    model_type      : "tree" uses TreeExplainer (fast for RF/XGB),
                      "linear" uses LinearExplainer,
                      "kernel" uses KernelExplainer (model-agnostic, slow)
    n_background    : number of background samples for KernelSHAP
    n_shap_samples  : if set, randomly subsample X to this many rows before
                      computing SHAP values.  mean |SHAP| converges well
                      at ~5 000 observations — no need for the full 700 K.
    random_state    : RNG seed for reproducible subsampling

    Returns
    -------
    shap.Explanation object
    """
    # ── Optional subsampling ─────────────────────────────────────────────────
    if n_shap_samples is not None and n_shap_samples < len(X):
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X), size=n_shap_samples, replace=False)
        X = X[idx]
        print(f"[SHAP] Subsampled to {n_shap_samples:,} observations for SHAP computation.")

    print(f"[SHAP] Computing SHAP values (type='{model_type}') for {X.shape[0]:,} observations …")

    if model_type == "tree":
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X, check_additivity=False)

    elif model_type == "linear":
        explainer = shap.LinearExplainer(model, X_background or X)
        shap_values = explainer(X)

    elif model_type == "kernel":
        if X_background is None:
            # Use a random subset as background
            idx = np.random.choice(len(X), min(n_background, len(X)), replace=False)
            X_background = X[idx]
        explainer   = shap.KernelExplainer(model.predict, X_background)
        shap_values = explainer.shap_values(X, nsamples="auto")
        # Wrap in Explanation for consistent API
        shap_values = shap.Explanation(
            values=shap_values,
            base_values=explainer.expected_value,
            data=X,
            feature_names=feature_names,
        )
    else:
        raise ValueError(f"Unknown model_type: '{model_type}'")

    # Attach feature names if not already present
    if feature_names and shap_values.feature_names is None:
        shap_values.feature_names = feature_names

    print(f"[SHAP] Done. SHAP array shape: {shap_values.values.shape}")
    return shap_values


# ─────────────────────────────────────────────────────────────────────────────
# Feature importance from SHAP
# ─────────────────────────────────────────────────────────────────────────────

def shap_feature_importance(shap_values: shap.Explanation) -> pd.Series:
    """
    Global SHAP importance = mean |SHAP value| per feature.
    Comparable to EBM's feature_importance() output.
    """
    vals  = np.abs(shap_values.values)
    names = shap_values.feature_names or [f"x{i}" for i in range(vals.shape[1])]
    return pd.Series(
        vals.mean(axis=0), index=names, name="SHAP_importance"
    ).sort_values(ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_shap_summary(
    shap_values: shap.Explanation,
    max_display: int = config.TOP_N_FEATURES,
    plot_type: str = "dot",        # "dot" (beeswarm) | "bar"
    model_name: str = "model",
    save: bool = True,
) -> None:
    """
    SHAP summary plot (beeswarm or bar chart).
    Shows global importance AND direction of effects.
    """
    plt.style.use(config.PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(8, max_display * 0.35 + 2))

    shap.plots.beeswarm(shap_values, max_display=max_display, show=False) \
        if plot_type == "dot" else \
        shap.plots.bar(shap_values, max_display=max_display, show=False)

    plt.title(f"SHAP Summary – {model_name}", fontsize=12)
    plt.tight_layout()

    if save:
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fname = config.FIGURES_DIR / f"shap_summary_{model_name}.{config.FIGURE_FORMAT}"
        fig.savefig(fname, dpi=config.FIGURE_DPI)
        print(f"[SHAP] Figure saved to {fname}")
    plt.show()


def plot_shap_dependence(
    shap_values: shap.Explanation,
    feature: str,
    interaction_feature: Optional[str] = None,
    model_name: str = "model",
    save: bool = True,
) -> None:
    """
    SHAP dependence plot for a single feature.
    Analogous to EBM shape function f_j(x_j).

    If interaction_feature is given, colours points by that feature
    to reveal interaction effects.
    """
    plt.style.use(config.PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(6, 4))

    shap.plots.scatter(
        shap_values[:, feature],
        color=shap_values[:, interaction_feature] if interaction_feature else None,
        ax=ax,
        show=False,
    )
    ax.set_title(f"SHAP Dependence: {feature}" +
                 (f" (colour: {interaction_feature})" if interaction_feature else ""),
                 fontsize=11)
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    plt.tight_layout()

    if save:
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fname = config.FIGURES_DIR / f"shap_dep_{model_name}_{feature}.{config.FIGURE_FORMAT}"
        fig.savefig(fname, dpi=config.FIGURE_DPI)
        print(f"[SHAP] Figure saved to {fname}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Consistency comparison helper
# ─────────────────────────────────────────────────────────────────────────────

def rank_correlation(
    shap_imp: pd.Series,
    ebm_imp:  pd.Series,
) -> float:
    """
    Spearman rank correlation between SHAP and EBM feature importances.
    A value close to 1 = consistent economic interpretation.
    """
    common = shap_imp.index.intersection(ebm_imp.index)
    if len(common) < 2:
        return np.nan
    from scipy.stats import spearmanr
    rho, pval = spearmanr(shap_imp[common], ebm_imp[common])
    print(f"[SHAP] Rank correlation (SHAP vs EBM): ρ={rho:.3f}  p={pval:.4f}")
    return float(rho)
