"""
src/explainability/pdp_analysis.py
=====================================
Partial Dependence Plots (PDP) for black-box models.

PDPs approximate the marginal effect of a feature by marginalising
over all other features. They are compared against EBM shape functions
to assess consistency of economic interpretations.

Reference: Friedman (2001), implemented via sklearn.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Optional, Tuple, Dict
from pathlib import Path
import sys

from sklearn.inspection import partial_dependence

sys.path.insert(0, str(Path(__file__).parents[2]))
import config


# ─────────────────────────────────────────────────────────────────────────────
# PDP computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_pdp(
    model,
    X: np.ndarray,
    feature_idx: int,
    grid_resolution: int = config.PDP_GRID_RESOLUTION,
    percentiles: Tuple[float, float] = (0.05, 0.95),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute partial dependence for a single feature.

    Parameters
    ----------
    model        : fitted sklearn-compatible model
    X            : feature matrix (training or test set)
    feature_idx  : index of the feature to analyse
    grid_resolution : number of grid points

    Returns
    -------
    grid : feature values (x-axis)
    pdp  : partial dependence values (y-axis)
    """
    result = partial_dependence(
        model, X,
        features=[feature_idx],
        grid_resolution=grid_resolution,
        percentiles=percentiles,
        kind="average",
    )
    grid = result["grid_values"][0]
    pdp  = result["average"][0]
    return grid, pdp


def compute_all_pdps(
    model,
    X: np.ndarray,
    feature_names: List[str],
    grid_resolution: int = config.PDP_GRID_RESOLUTION,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Compute PDPs for all features.

    Returns
    -------
    dict: {feature_name: (grid, pdp_values)}
    """
    pdps = {}
    for i, name in enumerate(feature_names):
        grid, pdp = compute_pdp(model, X, feature_idx=i,
                                grid_resolution=grid_resolution)
        pdps[name] = (grid, pdp)
        print(f"  [PDP] computed for '{name}'")
    return pdps


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_pdp(
    grid: np.ndarray,
    pdp: np.ndarray,
    feature_name: str,
    model_name: str = "model",
    ebm_shape: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    save: bool = True,
) -> None:
    """
    Plot a single PDP, optionally overlaid with the EBM shape function.

    This is the key comparison plot for the thesis:
    PDP (post-hoc approximation) vs. EBM shape function (exact).
    """
    plt.style.use(config.PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(grid, pdp, label=f"PDP – {model_name}", color="steelblue", linewidth=2)

    if ebm_shape is not None:
        ebm_x, ebm_f = ebm_shape
        ax.plot(ebm_x, ebm_f, label="EBM shape function",
                color="darkorange", linewidth=2, linestyle="--")

    ax.axhline(0, color="grey", linewidth=0.8, linestyle=":")
    ax.set_xlabel(feature_name, fontsize=11)
    ax.set_ylabel("Marginal effect on predicted return", fontsize=10)
    ax.set_title(f"Marginal Effect: {feature_name}", fontsize=12)
    ax.legend()
    plt.tight_layout()

    if save:
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fname = config.FIGURES_DIR / f"pdp_{model_name}_{feature_name}.{config.FIGURE_FORMAT}"
        fig.savefig(fname, dpi=config.FIGURE_DPI)
        print(f"[PDP] Figure saved to {fname}")
    plt.show()


def plot_pdp_grid(
    pdps: Dict[str, Tuple[np.ndarray, np.ndarray]],
    model_name: str = "model",
    n_cols: int = 4,
    save: bool = True,
    filename: str = "pdp_grid.pdf",
) -> None:
    """
    Multi-panel PDP grid for the top features.
    Useful for including in a thesis / paper appendix.
    """
    features = list(pdps.keys())
    n_feats  = len(features)
    n_rows   = (n_feats + n_cols - 1) // n_cols

    plt.style.use(config.PLOT_STYLE)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 4, n_rows * 3),
                             squeeze=False)

    for idx, feat in enumerate(features):
        ax   = axes[idx // n_cols][idx % n_cols]
        grid, pdp = pdps[feat]
        ax.plot(grid, pdp, color="steelblue", linewidth=1.5)
        ax.axhline(0, color="grey", linewidth=0.6, linestyle=":")
        ax.set_title(feat, fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("PD")

    # Hide unused subplots
    for idx in range(n_feats, n_rows * n_cols):
        axes[idx // n_cols][idx % n_cols].set_visible(False)

    fig.suptitle(f"Partial Dependence Plots – {model_name}", fontsize=12, y=1.01)
    plt.tight_layout()

    if save:
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        path = config.FIGURES_DIR / filename
        fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
        print(f"[PDP] Grid figure saved to {path}")
    plt.show()
