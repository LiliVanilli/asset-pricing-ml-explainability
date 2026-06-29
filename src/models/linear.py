"""
src/models/linear.py
=====================
Linear benchmark models:
  - OLS  (Ordinary Least Squares)
  - LASSO (L1-regularised regression with α tuned on validation set)

Both follow the asset-pricing convention:
  r_{i,t+1} = X_{i,t} @ β + ε_{i,t+1}
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from pathlib import Path
import sys

from sklearn.linear_model import LinearRegression, Lasso
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).parents[2]))
import config


# ─────────────────────────────────────────────────────────────────────────────
# OLS
# ─────────────────────────────────────────────────────────────────────────────

class OLSModel:
    """Ordinary Least Squares regression wrapper."""

    def __init__(self, feature_names: Optional[list] = None):
        self.feature_names = feature_names
        self.model = LinearRegression(fit_intercept=True)
        self.coef_  = None
        self.intercept_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OLSModel":
        self.model.fit(X, y)
        self.coef_      = self.model.coef_
        self.intercept_ = self.model.intercept_
        print(f"[OLS] fitted. Intercept: {self.intercept_:.6f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def get_coefficients(self) -> pd.Series:
        """Return coefficients as a named Series (if feature_names available)."""
        names = self.feature_names or [f"x{i}" for i in range(len(self.coef_))]
        return pd.Series(self.coef_, index=names, name="OLS_coef").sort_values(
            key=abs, ascending=False
        )


# ─────────────────────────────────────────────────────────────────────────────
# LASSO
# ─────────────────────────────────────────────────────────────────────────────

class LASSOModel:
    """
    LASSO regression with α selected by out-of-sample R² on the validation set.

    Mirrors the approach in Gu et al. (2020) and Bell et al. (2025).
    """

    def __init__(
        self,
        alphas: Optional[list] = None,
        feature_names: Optional[list] = None,
        random_state: int = config.RANDOM_STATE,
    ):
        self.alphas       = alphas or config.LASSO_ALPHAS
        self.feature_names = feature_names
        self.random_state = random_state

        self.best_alpha_  = None
        self.model        = None
        self.val_r2_grid_: Dict[float, float] = {}

    # ── Tuning ──────────────────────────────────────────────────────────────

    def tune(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   np.ndarray, y_val:   np.ndarray,
    ) -> float:
        """
        Grid-search over self.alphas; pick the one with the highest OOS R² on val.
        Saves the best-fitted model to self.model to avoid re-training in fit().
        Returns the best alpha.
        """
        from src.evaluation.metrics import oos_r2

        best_alpha, best_r2, best_model = None, -np.inf, None
        for a in self.alphas:
            m = Lasso(alpha=a, max_iter=10_000, fit_intercept=True,
                      random_state=self.random_state)
            m.fit(X_train, y_train)
            r2 = oos_r2(y_val, m.predict(X_val))
            self.val_r2_grid_[a] = r2
            print(f"  [LASSO] α={a:.5f}  val OOS-R²={r2:.4f}")
            if r2 > best_r2:
                best_r2, best_alpha, best_model = r2, a, m

        self.best_alpha_ = best_alpha
        self.model = best_model          # reuse — no second fit() needed
        self.val_r2_ = best_r2
        print(f"[LASSO] Best α={best_alpha}  val OOS-R²={best_r2:.4f}")
        return best_alpha

    # ── Fit (with optional tuning) ───────────────────────────────────────────

    def fit(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   Optional[np.ndarray] = None,
        y_val:   Optional[np.ndarray] = None,
        alpha:   Optional[float] = None,
    ) -> "LASSOModel":
        """
        Fit LASSO. If X_val / y_val are provided, tune alpha first.
        The best model from tuning is reused (no double-training).
        Otherwise use the supplied alpha or the first value in self.alphas.
        """
        if X_val is not None and y_val is not None:
            self.tune(X_train, y_train, X_val, y_val)
            # self.model was set by tune() — no second fit needed
        else:
            self.best_alpha_ = alpha or self.alphas[0]
            self.model = Lasso(
                alpha=self.best_alpha_, max_iter=10_000,
                fit_intercept=True, random_state=self.random_state,
            )
            self.model.fit(X_train, y_train)

        n_nonzero = np.sum(self.model.coef_ != 0)
        print(f"[LASSO] Fitted with α={self.best_alpha_}. "
              f"Non-zero coefficients: {n_nonzero}/{len(self.model.coef_)}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def get_coefficients(self) -> pd.Series:
        names = self.feature_names or [f"x{i}" for i in range(len(self.model.coef_))]
        return pd.Series(self.model.coef_, index=names, name="LASSO_coef").sort_values(
            key=abs, ascending=False
        )
