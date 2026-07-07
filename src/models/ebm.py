"""
src/models/ebm.py
==================
Explainable Boosting Machine (EBM) — the core interpretable model.

EBM is a Generalized Additive Model with pairwise interactions (GA2M):

    r_{i,t+1} = β + Σ_j f_j(x_{j,i,t}) + Σ_{j<k} f_{jk}(x_{j,i,t}, x_{k,i,t}) + ε

where each f_j is a smooth shape function learned by cyclic gradient boosting.
Pairwise interaction terms are detected via the FAST algorithm and ranked by
their contribution to the loss before fitting.

Based on: Nori et al. (2019), InterpretML (Microsoft).
Applied to equity returns following Bell et al. (2025).
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import sys

from interpret.glassbox import ExplainableBoostingRegressor
from sklearn.model_selection import ParameterGrid

sys.path.insert(0, str(Path(__file__).parents[2]))
import config


class EBMModel:
    """
    Wrapper around InterpretML's ExplainableBoostingRegressor.

    Provides fit / predict / explain methods consistent with the other
    model wrappers in this project. Early stopping uses an internal
    validation split held out from the training data (controlled by
    `early_stopping_rounds`); aggressive values (5–10) prevent overfitting
    and yield smoother, more interpretable shape functions.
    """

    def __init__(
        self,
        param_grid: Optional[Dict] = None,
        feature_names: Optional[List[str]] = None,
        random_state: int = config.RANDOM_STATE,
        early_stopping_rounds: int = 5,
        validation_size: float = 0.15,
    ):
        self.param_grid            = param_grid or config.EBM_PARAM_GRID
        self.feature_names         = feature_names
        self.random_state          = random_state
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_size       = validation_size
        self.model                 = None
        self.best_params_          = None
        self.val_r2_               = None

    def _build_feature_types(self) -> Optional[List[str]]:
        """
        Mark binary indicator features (divo, divi, …) as 'nominal' so the EBM
        creates a clean two-bin representation instead of a spike artefact.

        The spike arises because after cross-sectional z-scoring a binary
        feature the majority class sits at ≈-0.14 and the minority at ≈+7.
        Without this hint the EBM draws a steep continuous line between those
        two clusters, which the professor correctly flagged as economically
        uninterpretable.  Setting 'nominal' forces the EBM to treat each
        distinct value as its own category, producing a bar-style step function.
        """
        if not self.feature_names:
            return None
        return [
            "nominal" if f in config.BINARY_FEATURES else "continuous"
            for f in self.feature_names
        ]

    # ── Tuning ───────────────────────────────────────────────────────────────

    def _tune(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   np.ndarray, y_val:   np.ndarray,
    ) -> tuple:
        """
        Grid search over EBM hyperparameters.
        Returns (best_params, best_model) — the selected model is reused directly
        so we avoid training twice for single-combination grids.

        Early stopping patience is controlled by self.early_stopping_rounds.
        Lower values (3–5) stop sooner, yield smoother shape functions, and
        allow faster experimentation at the cost of potentially less signal.
        """
        from src.evaluation.metrics import oos_r2
        feature_types = self._build_feature_types()
        best_r2, best_params, best_model = -np.inf, None, None

        for params in ParameterGrid(self.param_grid):
            m = ExplainableBoostingRegressor(
                **params,
                early_stopping_rounds=self.early_stopping_rounds,
                validation_size=self.validation_size,
                feature_names=self.feature_names,
                feature_types=feature_types,
                random_state=self.random_state,
            )
            m.fit(X_train, y_train)
            r2 = oos_r2(y_val, m.predict(X_val))
            print(f"  [EBM] params={params}  val OOS-R²={r2:.4f}")
            if r2 > best_r2:
                best_r2, best_params, best_model = r2, params, m

        self.val_r2_ = best_r2
        print(f"[EBM] Best params: {best_params}  val OOS-R²: {best_r2:.4f}")
        return best_params, best_model

    # ── Fit ──────────────────────────────────────────────────────────────────

    def fit(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   Optional[np.ndarray] = None,
        y_val:   Optional[np.ndarray] = None,
    ) -> "EBMModel":
        """
        Tune (if val data provided) and fit the EBM.
        The model selected during tuning is reused directly — no double training.
        """
        if X_val is not None and y_val is not None:
            self.best_params_, self.model = self._tune(X_train, y_train, X_val, y_val)
        else:
            self.best_params_ = {
                "max_bins":          128,
                "interactions":      5,
                "learning_rate":     0.05,
                "max_rounds":        500,
                "min_samples_leaf":  10,
            }
            self.model = ExplainableBoostingRegressor(
                **self.best_params_,
                early_stopping_rounds=self.early_stopping_rounds,
                validation_size=self.validation_size,
                feature_names=self.feature_names,
                feature_types=self._build_feature_types(),
                random_state=self.random_state,
            )
            self.model.fit(X_train, y_train)

        print(f"[EBM] Model ready with {len(self.feature_names or [])} features.")
        return self

    # ── Prediction ───────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    # ── Interpretability ─────────────────────────────────────────────────────

    def feature_importance(self, univariate_only: bool = True) -> pd.Series:
        """
        Global feature importance: mean absolute contribution of each term
        across the training data. Analogous to Table 2 in Bell et al. (2025).

        Parameters
        ----------
        univariate_only : if True (default), exclude interaction terms so the
            result is directly comparable to OLS/LASSO/SHAP feature rankings.
            Set to False to include interaction term importances.
        """
        expl   = self.model.explain_global()
        data   = expl.data()
        names  = data["names"]
        scores = data["scores"]
        imp = pd.Series(scores, index=names, name="EBM_importance")

        if univariate_only:
            # Interaction term names contain " & " or " x " — filter them out
            interaction_seps = [" & ", " x ", " X ", " × ", " * "]
            is_interaction = imp.index.map(
                lambda n: any(sep in str(n) for sep in interaction_seps)
            )
            imp = imp[~is_interaction]

        return imp.sort_values(ascending=False)

    def get_shape_functions(self) -> Dict[str, pd.DataFrame]:
        """
        Return the shape function f_j(x_j) for each univariate feature.

        Returns
        -------
        dict mapping feature_name → DataFrame(x, f(x))
        """
        expl  = self.model.explain_global()
        names = expl.data()["names"]
        shapes: Dict[str, pd.DataFrame] = {}

        for i, name in enumerate(names):
            term_data = expl.data(i)
            # Only univariate terms (type == "univariate")
            if term_data.get("type") != "univariate":
                continue
            # InterpretML returns bin *edges* for "names" (n+1 values) but
            # bin *scores* for "scores" (n values). Trim the last edge so
            # the arrays are the same length before building the DataFrame.
            x_vals = term_data["names"]
            y_vals = term_data["scores"]
            if hasattr(x_vals, '__len__') and hasattr(y_vals, '__len__'):
                if len(x_vals) == len(y_vals) + 1:
                    x_vals = x_vals[:-1]
                elif len(x_vals) != len(y_vals):
                    continue   # skip malformed terms
            shapes[name] = pd.DataFrame({
                "x":    x_vals,
                "f(x)": y_vals,
            })
        return shapes

    def get_interactions(self) -> Dict[Tuple[str, str], pd.DataFrame]:
        """
        Return the pairwise interaction functions f_{jk}(x_j, x_k).

        Returns
        -------
        dict mapping (feat_j, feat_k) → DataFrame with columns
            [x_j_bin, x_k_bin, f(x_j, x_k)]
        """
        expl  = self.model.explain_global()
        names = expl.data()["names"]
        interactions: Dict[Tuple[str, str], pd.DataFrame] = {}

        for i, name in enumerate(names):
            term_data = expl.data(i)
            if term_data.get("type") != "interaction":
                continue
            # InterpretML uses different separators across versions:
            # " x ", " & ", " X ", " × " — try all of them.
            parts = None
            for sep in [" x ", " & ", " X ", " × ", " * "]:
                if sep in name:
                    parts = [p.strip() for p in name.split(sep, 1)]
                    break
            if parts is None or len(parts) != 2:
                continue   # skip unparseable interaction names
            feat_a, feat_b = parts
            # scores is a 2-D array; x_labels / y_labels are the bin edges
            scores = np.array(term_data["scores"])
            interactions[(feat_a, feat_b)] = {
                "x_labels": term_data.get("left_names", term_data.get("names", [])),
                "y_labels": term_data.get("right_names", []),
                "scores":   scores,
            }
        return interactions

    def get_local_explanation(self, X: np.ndarray, idx: int = 0) -> pd.Series:
        """
        Local explanation for a single observation (analogous to SHAP local).

        Parameters
        ----------
        X   : feature matrix
        idx : row index

        Returns
        -------
        pd.Series with term contributions for observation idx.
        """
        local_expl = self.model.explain_local(X)
        data       = local_expl.data(idx)
        return pd.Series(data["scores"], index=data["names"], name=f"local_obs_{idx}")
