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
    Features with near-constant values (percentiles too close) are skipped.
    """
    pdps = {}
    for i, name in enumerate(feature_names):
        try:
            grid, pdp = compute_pdp(model, X, feature_idx=i,
                                    grid_resolution=grid_resolution)
            pdps[name] = (grid, pdp)
            print(f"  [PDP] computed for '{name}'")
        except ValueError as e:
            if "percentiles" in str(e):
                print(f"  [PDP] skipped '{name}' (near-constant feature, no grid)")
            else:
                raise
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
    X_data: Optional[np.ndarray] = None,
    feature_idx: Optional[int] = None,
    save: bool = True,
) -> None:
    """
    Plot a single PDP, optionally overlaid with the EBM shape function.

    A small rug plot / density histogram is shown below the main axes when
    X_data and feature_idx are provided, so the reader can judge where the
    data is concentrated and avoid over-interpreting the tails of the PDP.

    Parameters
    ----------
    X_data      : full feature matrix used to derive the marginal distribution
    feature_idx : column index of the feature in X_data
    """
    plt.style.use(config.PLOT_STYLE)

    show_dist = X_data is not None and feature_idx is not None
    if show_dist:
        fig, (ax, ax_rug) = plt.subplots(
            2, 1, figsize=(6, 4.8),
            gridspec_kw={"height_ratios": [4, 1], "hspace": 0.05},
            sharex=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(grid, pdp, label=f"PDP – {model_name}", color="steelblue", linewidth=2)

    if ebm_shape is not None:
        ebm_x, ebm_f = ebm_shape
        ax.plot(ebm_x, ebm_f, label="EBM shape function",
                color="darkorange", linewidth=2, linestyle="--")

    ax.axhline(0, color="grey", linewidth=0.8, linestyle=":")
    ax.set_ylabel("Marginal effect on predicted return", fontsize=10)
    ax.set_title(f"Marginal Effect: {feature_name}", fontsize=12)
    ax.legend()

    if show_dist:
        feature_vals = X_data[:, feature_idx]
        # Clip to PDP grid range to avoid extreme tails
        feature_vals = feature_vals[
            (feature_vals >= grid.min()) & (feature_vals <= grid.max())
        ]
        ax_rug.hist(feature_vals, bins=50, color="steelblue", alpha=0.5, density=True)
        ax_rug.set_xlabel(feature_name, fontsize=11)
        ax_rug.set_ylabel("Density", fontsize=8)
        ax_rug.tick_params(labelsize=7)
    else:
        ax.set_xlabel(feature_name, fontsize=11)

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
    X_data: Optional[np.ndarray] = None,
    feature_names_all: Optional[List[str]] = None,
    save: bool = True,
    filename: str = "pdp_grid.pdf",
) -> None:
    """
    Multi-panel PDP grid for the top features.

    When X_data and feature_names_all are provided, a small density histogram
    is shown below each PDP panel — this reveals where in the feature space
    the data is concentrated, which is essential for interpreting the tails.

    Parameters
    ----------
    X_data            : full feature matrix for density estimation
    feature_names_all : list of all feature names (to map feat name → column idx)
    """
    feature_list = list(pdps.keys())
    n_feats      = len(feature_list)
    n_rows       = (n_feats + n_cols - 1) // n_cols
    show_dist    = X_data is not None and feature_names_all is not None

    plt.style.use(config.PLOT_STYLE)

    if show_dist:
        # Two rows per PDP panel: main PDP + density strip
        fig = plt.figure(figsize=(n_cols * 4, n_rows * 4))
        from matplotlib.gridspec import GridSpecFromSubplotSpec, GridSpec
        outer = GridSpec(n_rows, n_cols, figure=fig, hspace=0.5, wspace=0.35)
        panel_axes = []
        for r in range(n_rows):
            for c in range(n_cols):
                inner = GridSpecFromSubplotSpec(
                    2, 1, subplot_spec=outer[r, c],
                    height_ratios=[3, 1], hspace=0.05,
                )
                ax_main = fig.add_subplot(inner[0])
                ax_rug  = fig.add_subplot(inner[1], sharex=ax_main)
                panel_axes.append((ax_main, ax_rug))
    else:
        fig, axes_flat_arr = plt.subplots(n_rows, n_cols,
                                          figsize=(n_cols * 4, n_rows * 3),
                                          squeeze=False)
        panel_axes = [(ax, None) for ax in np.array(axes_flat_arr).flatten()]

    for idx, feat in enumerate(feature_list):
        ax, ax_rug = panel_axes[idx]
        grid, pdp  = pdps[feat]

        ax.plot(grid, pdp, color="steelblue", linewidth=1.5)
        ax.axhline(0, color="grey", linewidth=0.6, linestyle=":")
        ax.set_title(feat, fontsize=9)
        ax.set_ylabel("PD", fontsize=8)
        ax.tick_params(labelsize=7)

        if show_dist and ax_rug is not None and feat in feature_names_all:
            feat_idx  = feature_names_all.index(feat)
            vals      = X_data[:, feat_idx]
            vals_clip = vals[(vals >= grid.min()) & (vals <= grid.max())]
            ax_rug.hist(vals_clip, bins=30, color="steelblue", alpha=0.45, density=True)
            ax_rug.set_ylabel("dens.", fontsize=6)
            ax_rug.tick_params(labelsize=6)
            plt.setp(ax.get_xticklabels(), visible=False)
        else:
            ax.set_xlabel(feat, fontsize=8)
            if ax_rug is not None:
                ax_rug.set_visible(False)

    # Hide unused panels
    for idx in range(n_feats, n_rows * n_cols):
        ax, ax_rug = panel_axes[idx]
        ax.set_visible(False)
        if ax_rug is not None:
            ax_rug.set_visible(False)

    fig.suptitle(f"Partial Dependence Plots – {model_name}", fontsize=12)
    plt.tight_layout()

    if save:
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        path = config.FIGURES_DIR / filename
        fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
        print(f"[PDP] Grid figure saved to {path}")
    plt.show()
