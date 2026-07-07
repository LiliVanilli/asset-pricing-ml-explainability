"""
src/explainability/comparison.py
==================================
Comparison framework for the research question:

  "Do different ML models and explainability techniques yield consistent
   economic interpretations of the drivers of asset returns?"

This module implements Section 1.8 of the Research Design:
  - Feature importance rankings comparison
  - Direction and shape of feature effects comparison
  - Presence and strength of interactions

Based on Bell et al. (2025), Section 6 (SHAP vs EBM comparison).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from scipy.stats import spearmanr
import sys

sys.path.insert(0, str(Path(__file__).parents[2]))
import config


# ─────────────────────────────────────────────────────────────────────────────
# 1. Feature importance ranking comparison
# ─────────────────────────────────────────────────────────────────────────────

def importance_comparison_table(
    importances: Dict[str, pd.Series],
    top_n: int = config.TOP_N_FEATURES,
) -> pd.DataFrame:
    """
    Build a side-by-side table of top-N feature importance rankings
    across all models.

    Parameters
    ----------
    importances : {model_name: pd.Series(feature → importance score)}
    top_n       : how many top features to show per model

    Returns
    -------
    pd.DataFrame  with rank columns per model
    """
    rank_dfs = {}
    for model_name, imp in importances.items():
        ranked = imp.rank(ascending=False, method="min").astype(int)
        rank_dfs[model_name] = ranked

    # Combine into a single DataFrame, aligned by feature name
    df = pd.DataFrame(rank_dfs)

    # Sort by average rank across models
    df["avg_rank"] = df.mean(axis=1)
    df = df.sort_values("avg_rank").drop(columns="avg_rank")

    # Keep only features that appear in the top-N for at least one model
    mask = (df <= top_n).any(axis=1)
    return df[mask].head(top_n)


def rank_correlation_matrix(
    importances: Dict[str, pd.Series],
) -> pd.DataFrame:
    """
    Spearman rank correlation matrix across all model importance rankings.
    A value near 1 = consistent economic interpretation.
    """
    names  = list(importances.keys())
    matrix = pd.DataFrame(np.nan, index=names, columns=names)

    for a in names:
        for b in names:
            common = importances[a].index.intersection(importances[b].index)
            if len(common) < 2:
                continue
            rho, _ = spearmanr(importances[a][common], importances[b][common])
            matrix.loc[a, b] = rho

    return matrix


def plot_importance_comparison(
    importances: Dict[str, pd.Series],
    top_n: int = 15,
    save: bool = True,
    filename: str = "importance_comparison.pdf",
) -> None:
    """
    Side-by-side bar charts of top-N feature importances for all models.
    """
    plt.style.use(config.PLOT_STYLE)
    n_models = len(importances)
    ncols = min(n_models, 3)
    nrows = (n_models + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(ncols * 5, nrows * 5),
        constrained_layout=True,
    )
    axes_flat = list(np.array(axes).flatten())

    # Hide unused subplots if grid is larger than n_models
    for ax in axes_flat[n_models:]:
        ax.set_visible(False)

    base_colors = ["steelblue", "darkorange", "seagreen", "crimson", "purple", "goldenrod"]
    colors = (base_colors * ((n_models // len(base_colors)) + 1))[:n_models]

    for ax, (name, imp), color in zip(axes_flat, importances.items(), colors):
        top = imp.nlargest(top_n)
        ax.barh(top.index[::-1], top.values[::-1], color=color, alpha=0.8)
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Importance score")
        ax.tick_params(labelsize=8)

    fig.suptitle("Feature Importance Comparison Across Models", fontsize=13)

    if save:
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        path = config.FIGURES_DIR / filename
        fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
        print(f"[comparison] Figure saved to {path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Shape function comparison (EBM vs PDP vs SHAP dependence)
# ─────────────────────────────────────────────────────────────────────────────

def plot_shape_comparison(
    feature: str,
    ebm_shape:  Optional[Tuple[np.ndarray, np.ndarray]],
    pdp_shapes: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    save: bool = True,
) -> None:
    """
    Two-panel comparison of EBM intrinsic shape function vs post-hoc PDPs.

    Panel (a) — EBM shape function on its own scale, showing the full
    nonlinear effect including any sharp localised transitions.

    Panel (b) — All PDP curves centred and plotted on *their own* scale so
    the reader can judge the PDP effect independently.  An annotation box
    reports the total-range ratio between EBM and each PDP, making the
    scale difference immediately legible.

    This two-panel layout replaces the previous dual-y-axis design, which
    hid the scale discrepancy and made the PDP curves appear artificially
    similar to the EBM curve.
    """
    plt.style.use(config.PLOT_STYLE)

    has_pdp = bool(pdp_shapes)
    ncols   = 2 if has_pdp else 1
    fig, axes = plt.subplots(1, ncols, figsize=(11 if has_pdp else 6, 4.0))
    if ncols == 1:
        axes = [axes]          # always a list for uniform indexing

    ax1 = axes[0]

    # ── Panel (a): EBM ───────────────────────────────────────────────────────
    if ebm_shape is not None:
        ebm_x, ebm_y = ebm_shape
        ax1.plot(ebm_x, ebm_y, color="darkorange", linewidth=2.5,
                 label="EBM (intrinsic)", zorder=3)

        # Annotate peak and trough for quick reading
        i_max = int(np.argmax(ebm_y)); i_min = int(np.argmin(ebm_y))
        for idx, label in [(i_max, f"peak {ebm_y[i_max]:+.3f}"),
                           (i_min, f"trough {ebm_y[i_min]:+.3f}")]:
            ax1.annotate(
                label,
                xy=(ebm_x[idx], ebm_y[idx]),
                xytext=(ebm_x[idx] + (ebm_x.max() - ebm_x.min()) * 0.08,
                        ebm_y[idx] * 0.70),
                fontsize=7.5, color="darkorange",
                arrowprops=dict(arrowstyle="->", color="darkorange", lw=0.8),
            )

    ax1.axhline(0, color="grey", linewidth=0.7, linestyle=":")
    ax1.set_xlabel(feature, fontsize=11)
    ax1.set_ylabel(r"Shape function $f(x)$", fontsize=10)
    title_a = "(a) EBM: Intrinsic Shape Function" if has_pdp else f"EBM Shape Function: {feature}"
    ax1.set_title(title_a, fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=9)

    # ── Panel (b): PDPs (centred, own scale) ─────────────────────────────────
    if has_pdp:
        ax2 = axes[1]
        pdp_colors   = ["steelblue", "seagreen", "crimson", "purple"]
        pdp_styles   = ["--", "-.", ":", "--"]
        ebm_range    = float(np.ptp(ebm_shape[1])) if ebm_shape is not None else np.nan
        range_lines  = []

        for (name, shape), color, ls in zip(
                pdp_shapes.items(), pdp_colors, pdp_styles):
            grid, pdp = shape
            pdp_c = pdp - pdp.mean()
            ax2.plot(grid, pdp_c, color=color, linewidth=2.0,
                     linestyle=ls, label=f"PDP \u2013 {name}")
            pdp_range = float(np.ptp(pdp_c))
            ratio     = ebm_range / pdp_range if pdp_range > 0 else float("inf")
            range_lines.append(
                f"  {name}: {pdp_range:.4f}"
                + (f"  ({ratio:.0f}\u00d7 smaller)" if np.isfinite(ratio) else "  (flat)")
            )

        ax2.axhline(0, color="grey", linewidth=0.7, linestyle=":")
        ax2.set_xlabel(feature, fontsize=11)
        ax2.set_ylabel("PDP centred effect", fontsize=10)
        ax2.set_title("(b) Post-hoc PDPs (centred, own scale)",
                      fontsize=10.5, fontweight="bold")
        ax2.legend(fontsize=9)

        # Annotation box with ranges
        box_text = "Total effect range:\n" + "\n".join(range_lines)
        if ebm_shape is not None:
            box_text += f"\n  (EBM: {ebm_range:.4f})"
        ax2.text(
            0.97, 0.97, box_text,
            transform=ax2.transAxes, fontsize=7.5, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                      edgecolor="#cccccc", alpha=0.9),
        )

    title = f"Shape Function Comparison: {feature}"
    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if save:
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        path = config.FIGURES_DIR / f"shape_comparison_{feature}.{config.FIGURE_FORMAT}"
        fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
        print(f"[comparison] Figure saved to {path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Full consistency report
# ─────────────────────────────────────────────────────────────────────────────

def consistency_report(
    importances: Dict[str, pd.Series],
    save: bool = True,
    filename: str = "consistency_report.csv",
) -> pd.DataFrame:
    """
    Generate a structured consistency report:
      - Rank correlation matrix
      - Top-10 features per model
      - Features that are consistently important (appear in ALL models' top-10)

    Returns the rank correlation matrix.
    """
    corr_matrix = rank_correlation_matrix(importances)

    # Consistently important features
    top10_sets = {name: set(imp.nlargest(10).index) for name, imp in importances.items()}
    consistent = set.intersection(*top10_sets.values()) if top10_sets else set()

    print("\n" + "="*60)
    print("CONSISTENCY REPORT")
    print("="*60)
    print("\nSpearman Rank Correlation Matrix:")
    print(corr_matrix.round(3).to_string())
    print(f"\nFeatures in top-10 of ALL models ({len(consistent)}):")
    for feat in sorted(consistent):
        print(f"  • {feat}")
    print("="*60 + "\n")

    if save:
        config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
        path = config.TABLES_DIR / filename
        corr_matrix.to_csv(path)
        print(f"[comparison] Report saved to {path}")

    return corr_matrix
