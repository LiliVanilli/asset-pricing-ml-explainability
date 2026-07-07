"""
src/training/experiment.py
===========================
MLflow experiment tracking + Optuna hyperparameter tuning for all models.

Usage from the notebook:
    from src.training.experiment import tune_rf, tune_xgb, tune_ebm, tune_lasso

Each function:
  1. Runs hyperparameter search (Optuna for RF/XGB, grid search for EBM/LASSO).
  2. Logs every trial as a nested MLflow run.
  3. Returns the best fitted model + best params.

MLflow UI:
    cd code && mlflow ui --port 5000
    → open http://localhost:5000 in browser
"""

import numpy as np
import pandas as pd
import mlflow
import optuna
import logging
from typing import Dict, Optional, List, Tuple, Any
from pathlib import Path
import sys

from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb_lib

optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.getLogger("mlflow").setLevel(logging.WARNING)

sys.path.insert(0, str(Path(__file__).parents[2]))
import config
from src.evaluation.metrics import oos_r2, full_metrics


# ─────────────────────────────────────────────────────────────────────────────
# MLflow helpers
# ─────────────────────────────────────────────────────────────────────────────

def setup_mlflow(experiment_name: str = "asset_pricing_ml",
                 db_path: str = "mlflow.db") -> str:
    """
    Initialise MLflow with a local SQLite tracking store.
    The database is created automatically on first call.
    Returns the experiment ID.

    View results after the run:
        cd code && mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
    """
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment(experiment_name)
    exp = mlflow.get_experiment_by_name(experiment_name)
    return exp.experiment_id


def log_test_metrics(y_test: np.ndarray, y_pred: np.ndarray,
                     dates_test: np.ndarray, prefix: str = "test") -> None:
    """Log all five test-set metrics to the active MLflow run."""
    m = full_metrics(y_test, y_pred, dates_test)
    for k, v in m.items():
        mlflow.log_metric(f"{prefix}_{k}", v)


# ─────────────────────────────────────────────────────────────────────────────
# LASSO  (alpha grid search + MLflow logging)
# ─────────────────────────────────────────────────────────────────────────────

def tune_lasso(
    X_train, y_train, X_val, y_val,
    X_test, y_test, dates_test,
    feature_names: Optional[List[str]] = None,
    alphas: Optional[List[float]] = None,
    run_name: str = "LASSO",
):
    """Grid search over LASSO alphas with MLflow logging."""
    from sklearn.linear_model import Lasso
    from src.models.linear import LASSOModel

    alphas = alphas or config.LASSO_ALPHAS

    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("alphas_tested", str(alphas))
        best_r2, best_model, best_alpha = -np.inf, None, None

        for a in alphas:
            with mlflow.start_run(run_name=f"alpha={a:.1e}", nested=True):
                m = Lasso(alpha=a, max_iter=10_000, fit_intercept=True,
                          random_state=config.RANDOM_STATE)
                m.fit(X_train, y_train)
                r2 = oos_r2(y_val, m.predict(X_val))
                mlflow.log_param("alpha", a)
                mlflow.log_metric("val_OOS_R2", r2)
                print(f"  [LASSO] α={a:.5f}  val OOS-R²={r2:.4f}")
                if r2 > best_r2:
                    best_r2, best_model, best_alpha = r2, m, a

        mlflow.log_param("best_alpha", best_alpha)
        mlflow.log_metric("val_OOS_R2", best_r2)
        log_test_metrics(y_test, best_model.predict(X_test), dates_test)

        n_nz = np.sum(best_model.coef_ != 0)
        mlflow.log_metric("n_nonzero_features", n_nz)
        print(f"[LASSO] Best α={best_alpha}  val OOS-R²={best_r2:.4f}  "
              f"non-zero: {n_nz}/{len(best_model.coef_)}")

    # Wrap in LASSOModel for API consistency
    wrapper = LASSOModel(alphas=alphas, feature_names=feature_names)
    wrapper.best_alpha_ = best_alpha
    wrapper.model       = best_model
    wrapper.val_r2_     = best_r2
    return wrapper, best_alpha


# ─────────────────────────────────────────────────────────────────────────────
# Random Forest  (Optuna + MLflow)
# ─────────────────────────────────────────────────────────────────────────────

def tune_rf(
    X_train, y_train, X_val, y_val,
    X_test, y_test, dates_test,
    feature_names: Optional[List[str]] = None,
    n_trials: int = 15,
    run_name: str = "RandomForest",
):
    """Optuna hyperparameter search for Random Forest with nested MLflow runs."""

    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("n_trials", n_trials)
        mlflow.log_param("optimizer", "optuna_tpe")

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators":    trial.suggest_categorical("n_estimators",    [200, 300, 500]),
                "max_depth":       trial.suggest_categorical("max_depth",        [3, 5, 10]),
                "max_features":    trial.suggest_float(      "max_features",     0.1, 0.5),
                "min_samples_leaf":trial.suggest_categorical("min_samples_leaf", [5, 10, 20, 50]),
            }
            with mlflow.start_run(run_name=f"RF_trial_{trial.number}", nested=True):
                mlflow.log_params(params)
                m = RandomForestRegressor(
                    **params, n_jobs=-1, random_state=config.RANDOM_STATE)
                m.fit(X_train, y_train)
                r2 = oos_r2(y_val, m.predict(X_val))
                mlflow.log_metric("val_OOS_R2", r2)
            print(f"  [RF] trial {trial.number:2d}  params={params}  "
                  f"val R²={r2:.4f}")
            return r2

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        best_p = study.best_params
        print(f"\n[RF] Best params: {best_p}  val OOS-R²={study.best_value:.4f}")

        # Retrain on full train+val with best params
        best_model = RandomForestRegressor(
            **best_p, n_jobs=-1, random_state=config.RANDOM_STATE)
        best_model.fit(X_train, y_train)

        mlflow.log_params(best_p)
        mlflow.log_metric("val_OOS_R2", study.best_value)
        log_test_metrics(y_test, best_model.predict(X_test), dates_test)

    from src.models.tree_based import RandomForestModel
    wrapper = RandomForestModel(feature_names=feature_names)
    wrapper.model        = best_model
    wrapper.best_params_ = best_p
    wrapper.val_r2_      = study.best_value
    return wrapper, best_p


# ─────────────────────────────────────────────────────────────────────────────
# XGBoost  (Optuna + MLflow)
# ─────────────────────────────────────────────────────────────────────────────

def tune_xgb(
    X_train, y_train, X_val, y_val,
    X_test, y_test, dates_test,
    feature_names: Optional[List[str]] = None,
    n_trials: int = 15,
    run_name: str = "XGBoost",
):
    """Optuna hyperparameter search for XGBoost with nested MLflow runs."""

    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("n_trials", n_trials)
        mlflow.log_param("optimizer", "optuna_tpe")

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators":     trial.suggest_categorical("n_estimators",     [200, 300, 500]),
                "max_depth":        trial.suggest_int(        "max_depth",         2, 6),
                "learning_rate":    trial.suggest_float(      "learning_rate",     0.005, 0.1, log=True),
                "subsample":        trial.suggest_float(      "subsample",         0.5, 1.0),
                "colsample_bytree": trial.suggest_float(      "colsample_bytree",  0.5, 1.0),
                "reg_lambda":       trial.suggest_float(      "reg_lambda",        0.1, 10.0, log=True),
            }
            with mlflow.start_run(run_name=f"XGB_trial_{trial.number}", nested=True):
                mlflow.log_params(params)
                m = xgb_lib.XGBRegressor(
                    **params,
                    objective="reg:squarederror",
                    tree_method="hist",
                    early_stopping_rounds=30,
                    random_state=config.RANDOM_STATE,
                    n_jobs=-1,
                )
                m.fit(X_train, y_train,
                      eval_set=[(X_val, y_val)], verbose=False)
                r2 = oos_r2(y_val, m.predict(X_val))
                mlflow.log_metric("val_OOS_R2", r2)
            print(f"  [XGB] trial {trial.number:2d}  params={params}  "
                  f"val R²={r2:.4f}")
            return r2

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        best_p = study.best_params
        print(f"\n[XGB] Best params: {best_p}  val OOS-R²={study.best_value:.4f}")

        best_model = xgb_lib.XGBRegressor(
            **best_p,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
        best_model.fit(X_train, y_train)

        mlflow.log_params(best_p)
        mlflow.log_metric("val_OOS_R2", study.best_value)
        log_test_metrics(y_test, best_model.predict(X_test), dates_test)

    from src.models.tree_based import XGBoostModel
    wrapper = XGBoostModel(feature_names=feature_names)
    wrapper.model        = best_model
    wrapper.best_params_ = best_p
    wrapper.val_r2_      = study.best_value
    return wrapper, best_p


# ─────────────────────────────────────────────────────────────────────────────
# EBM  (grid search + MLflow)
# ─────────────────────────────────────────────────────────────────────────────

# 6-config grid: learning_rate × min_samples_leaf
EBM_TUNE_GRID = [
    {"learning_rate": 0.01,  "min_samples_leaf": 20,  "early_stopping_rounds": 5},
    {"learning_rate": 0.01,  "min_samples_leaf": 50,  "early_stopping_rounds": 5},
    {"learning_rate": 0.01,  "min_samples_leaf": 100, "early_stopping_rounds": 5},
    {"learning_rate": 0.005, "min_samples_leaf": 20,  "early_stopping_rounds": 3},
    {"learning_rate": 0.005, "min_samples_leaf": 50,  "early_stopping_rounds": 3},
    {"learning_rate": 0.005, "min_samples_leaf": 100, "early_stopping_rounds": 3},
]
EBM_FIXED = {"max_bins": 128, "interactions": 0, "max_rounds": 300}


def tune_ebm(
    X_train, y_train, X_val, y_val,
    X_test, y_test, dates_test,
    feature_names: Optional[List[str]] = None,
    grid: Optional[List[Dict]] = None,
    run_name: str = "EBM",
):
    """Grid search over EBM hyperparameters with nested MLflow runs."""
    from interpret.glassbox import ExplainableBoostingRegressor
    from src.models.ebm import EBMModel

    grid = grid or EBM_TUNE_GRID

    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("n_configs", len(grid))
        mlflow.log_params(EBM_FIXED)

        best_r2, best_model, best_cfg = -np.inf, None, None

        for i, cfg in enumerate(grid):
            all_params = {**EBM_FIXED, **{k: v for k, v in cfg.items()
                                          if k != "early_stopping_rounds"}}
            es_rounds = cfg.get("early_stopping_rounds", 5)

            with mlflow.start_run(run_name=f"EBM_config_{i}", nested=True):
                mlflow.log_params({**all_params, "early_stopping_rounds": es_rounds})

                # Build feature_types for binary indicators
                wrapper = EBMModel(
                    param_grid={k: [v] for k, v in all_params.items()},
                    feature_names=feature_names,
                    early_stopping_rounds=es_rounds,
                )
                feature_types = wrapper._build_feature_types()

                m = ExplainableBoostingRegressor(
                    **all_params,
                    early_stopping_rounds=es_rounds,
                    validation_size=0.15,
                    feature_names=feature_names,
                    feature_types=feature_types,
                    random_state=config.RANDOM_STATE,
                )
                m.fit(X_train, y_train)
                r2 = oos_r2(y_val, m.predict(X_val))
                mlflow.log_metric("val_OOS_R2", r2)

            print(f"  [EBM] config {i}: {cfg}  val OOS-R²={r2:.4f}")
            if r2 > best_r2:
                best_r2, best_model, best_cfg = r2, m, cfg

        full_cfg = {**EBM_FIXED, **best_cfg}
        print(f"\n[EBM] Best config: {full_cfg}  val OOS-R²={best_r2:.4f}")

        mlflow.log_params(full_cfg)
        mlflow.log_metric("val_OOS_R2", best_r2)
        log_test_metrics(y_test, best_model.predict(X_test), dates_test)

    wrapper = EBMModel(
        param_grid={k: [v] for k, v in EBM_FIXED.items()},
        feature_names=feature_names,
        early_stopping_rounds=best_cfg.get("early_stopping_rounds", 5),
    )
    wrapper.model        = best_model
    wrapper.best_params_ = full_cfg
    wrapper.val_r2_      = best_r2
    return wrapper, full_cfg
