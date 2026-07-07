"""
src/models/tree_based.py
=========================
Black-box tree ensemble models:
  - Random Forest   (sklearn)
  - XGBoost

Hyperparameters are tuned via a simple grid-search on the validation set
using OOS R² as the criterion (standard in asset pricing).
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List
from pathlib import Path
import sys

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterGrid
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).parents[2]))
import config


# ─────────────────────────────────────────────────────────────────────────────
# Shared helper
# ─────────────────────────────────────────────────────────────────────────────

def _grid_search(model_cls, param_grid, X_train, y_train, X_val, y_val,
                 fit_kwargs=None, fixed_params=None, verbose=True):
    """
    Minimal grid search: iterate over all parameter combinations,
    fit on train, evaluate OOS R² on val.
    Returns (best_params, best_r2, best_model).

    fixed_params : extra constructor kwargs passed to every model instance
                   (e.g. {"n_jobs": -1} to enable parallel tree fitting).
    """
    from src.evaluation.metrics import oos_r2
    fit_kwargs   = fit_kwargs or {}
    fixed_params = fixed_params or {}
    best_r2, best_params, best_model = -np.inf, None, None

    for params in ParameterGrid(param_grid):
        m = model_cls(**params, **fixed_params, random_state=config.RANDOM_STATE)
        m.fit(X_train, y_train, **fit_kwargs)
        r2 = oos_r2(y_val, m.predict(X_val))
        if verbose:
            print(f"  params={params}  val OOS-R²={r2:.4f}")
        if r2 > best_r2:
            best_r2, best_params, best_model = r2, params, m

    return best_params, best_r2, best_model


# ─────────────────────────────────────────────────────────────────────────────
# Random Forest
# ─────────────────────────────────────────────────────────────────────────────

class RandomForestModel:
    """
    Random Forest regressor wrapper with validation-set tuning.
    """

    def __init__(
        self,
        param_grid: Optional[Dict] = None,
        feature_names: Optional[List[str]] = None,
    ):
        self.param_grid    = param_grid or config.RF_PARAM_GRID
        self.feature_names = feature_names
        self.model         = None
        self.best_params_  = None
        self.val_r2_       = None

    def fit(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   Optional[np.ndarray] = None,
        y_val:   Optional[np.ndarray] = None,
    ) -> "RandomForestModel":
        """
        If validation data provided → tune hyperparameters first.
        Otherwise use sklearn defaults.
        """
        if X_val is not None and y_val is not None:
            print("[RandomForest] Tuning hyperparameters …")
            best_params, best_r2, best_model = _grid_search(
                RandomForestRegressor, self.param_grid,
                X_train, y_train, X_val, y_val,
                fixed_params={"n_jobs": -1},
            )
            self.best_params_, self.val_r2_ = best_params, best_r2
            self.model = best_model
        else:
            self.model = RandomForestRegressor(
                n_estimators=500, max_depth=5,
                random_state=config.RANDOM_STATE, n_jobs=-1,
            )
            self.model.fit(X_train, y_train)

        print(f"[RandomForest] Fitted. Best params: {self.best_params_}  "
              f"val OOS-R²: {self.val_r2_}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def feature_importance(self) -> pd.Series:
        """Return MDI (mean decrease impurity) feature importances."""
        names = self.feature_names or [f"x{i}" for i in range(len(self.model.feature_importances_))]
        return pd.Series(
            self.model.feature_importances_, index=names, name="RF_importance"
        ).sort_values(ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# XGBoost
# ─────────────────────────────────────────────────────────────────────────────

class XGBoostModel:
    """
    XGBoost regressor wrapper with validation-set early stopping & tuning.
    """

    def __init__(
        self,
        param_grid: Optional[Dict] = None,
        feature_names: Optional[List[str]] = None,
    ):
        self.param_grid    = param_grid or config.XGB_PARAM_GRID
        self.feature_names = feature_names
        self.model         = None
        self.best_params_  = None
        self.val_r2_       = None

    def fit(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   Optional[np.ndarray] = None,
        y_val:   Optional[np.ndarray] = None,
    ) -> "XGBoostModel":
        """
        Tune + fit XGBoost. Uses early stopping on val set when available.
        """
        from src.evaluation.metrics import oos_r2
        best_r2, best_model, best_params = -np.inf, None, None

        for params in ParameterGrid(self.param_grid):
            model_params = {
                **params,
                "objective":            "reg:squarederror",
                "random_state":         config.RANDOM_STATE,
                "n_jobs":               -1,
                "tree_method":          "hist",
            }

            if X_val is not None and y_val is not None:
                # early_stopping_rounds must be set in the constructor (XGBoost ≥ 2.0)
                model_params["early_stopping_rounds"] = 50

            m = xgb.XGBRegressor(**model_params)

            if X_val is not None and y_val is not None:
                m.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    verbose=False,
                )
                r2 = oos_r2(y_val, m.predict(X_val))
            else:
                m.fit(X_train, y_train)
                r2 = np.nan

            print(f"  [XGB] params={params}  val OOS-R²={r2:.4f}")
            if np.isnan(r2) or r2 > best_r2:
                best_r2, best_model, best_params = r2, m, params

        self.model        = best_model
        self.best_params_ = best_params
        self.val_r2_      = best_r2
        print(f"[XGBoost] Fitted. Best params: {best_params}  val OOS-R²: {best_r2:.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def feature_importance(self, importance_type: str = "gain") -> pd.Series:
        """
        Return feature importances.
        importance_type : 'gain' | 'weight' | 'cover'
        """
        scores = self.model.get_booster().get_score(importance_type=importance_type)
        names  = self.feature_names or list(scores.keys())
        # Map f0, f1, … back to feature names if needed
        if self.feature_names and all(k.startswith("f") and k[1:].isdigit() for k in scores):
            scores = {self.feature_names[int(k[1:])]: v for k, v in scores.items()}
        return pd.Series(scores, name=f"XGB_{importance_type}").sort_values(ascending=False)
