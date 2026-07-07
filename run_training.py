"""
run_training.py
================
One-shot training + evaluation script for the seminar paper pipeline.
Run this from the project root after preprocessing is complete:

    python run_training.py

Prerequisites (install once):
    pip install numpy pandas scikit-learn xgboost interpret shap matplotlib seaborn

Outputs (all saved automatically):
    results/tables/model_comparison.csv  — OOS R² / MSE table
    results/tables/ols_coefficients.csv
    results/tables/lasso_coefficients.csv
    results/figures/return_distributions.pdf
    results/figures/temporal_oos_r2.pdf
    models/ols.pkl | lasso.pkl | rf.pkl | xgb.pkl | ebm.pkl

The script also prints a results summary at the end.
"""

import sys, time, pickle
from pathlib import Path

# ── Bootstrap path ────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless rendering
import matplotlib.pyplot as plt

import config
from src.models.linear     import OLSModel, LASSOModel
from src.models.tree_based import RandomForestModel, XGBoostModel
from src.models.ebm        import EBMModel
from src.evaluation.metrics import oos_r2, compare_models, save_comparison_table, temporal_oos_r2, plot_temporal_r2

np.random.seed(config.RANDOM_STATE)


# ─────────────────────────────────────────────────────────────────────────────
# 0. Paths
# ─────────────────────────────────────────────────────────────────────────────
config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Load preprocessed splits
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("1. Loading preprocessed splits …")
t0 = time.time()

dtype_map = {f: "float32" for f in config.ALL_FEATURES}

train_df = pd.read_csv(config.DATA_PROC / "train.csv", parse_dates=[config.DATE_COL], dtype=dtype_map)
val_df   = pd.read_csv(config.DATA_PROC / "val.csv",   parse_dates=[config.DATE_COL], dtype=dtype_map)
test_df  = pd.read_csv(config.DATA_PROC / "test.csv",  parse_dates=[config.DATE_COL], dtype=dtype_map)

features = config.ALL_FEATURES

X_train = train_df[features].values.astype("float32")
y_train = train_df[config.TARGET_COL].values.astype("float32")
X_val   = val_df[features].values.astype("float32")
y_val   = val_df[config.TARGET_COL].values.astype("float32")
X_test  = test_df[features].values.astype("float32")
y_test  = test_df[config.TARGET_COL].values.astype("float32")
dates_test = test_df[config.DATE_COL].values

print(f"  Train  : {X_train.shape}  ({train_df[config.DATE_COL].dt.year.min()}–{train_df[config.DATE_COL].dt.year.max()})")
print(f"  Val    : {X_val.shape}  ({val_df[config.DATE_COL].dt.year.min()}–{val_df[config.DATE_COL].dt.year.max()})")
print(f"  Test   : {X_test.shape}  ({test_df[config.DATE_COL].dt.year.min()}–{test_df[config.DATE_COL].dt.year.max()})")
print(f"  NaN in X_train: {np.isnan(X_train).sum()}")
print(f"  Loaded in {time.time()-t0:.1f}s")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Return distribution plot
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 3), sharey=True)
for ax, (label, y) in zip(axes, [("Train", y_train), ("Val", y_val), ("Test", y_test)]):
    ax.hist(y, bins=100, range=(-0.5, 0.5), color="steelblue", edgecolor="none", alpha=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"{label}  (μ={y.mean():.4f}, σ={y.std():.4f})")
    ax.set_xlabel("Excess return")
    ax.set_ylabel("Count")
plt.suptitle("Distribution of monthly excess returns by split", y=1.02)
plt.tight_layout()
plt.savefig(config.FIGURES_DIR / f"return_distributions.{config.FIGURE_FORMAT}",
            dpi=config.FIGURE_DPI, format=config.FIGURE_FORMAT, bbox_inches="tight")
plt.close()
print("  Return distribution plot saved.")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Model training
# ─────────────────────────────────────────────────────────────────────────────
predictions = {}

# ── 3.1 OLS ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3.1 OLS …")
t1 = time.time()

ols = OLSModel(feature_names=features)
ols.fit(X_train, y_train)
predictions["OLS"] = {"val": ols.predict(X_val), "test": ols.predict(X_test)}

# Save coefficients
coef_ols = ols.get_coefficients()
coef_ols.to_csv(config.TABLES_DIR / "ols_coefficients.csv", header=True)

print(f"  OLS done in {time.time()-t1:.1f}s")
print(f"  Val OOS-R²  : {oos_r2(y_val,  predictions['OLS']['val']):.4f}")
print(f"  Test OOS-R² : {oos_r2(y_test, predictions['OLS']['test']):.4f}")
print("  Top-5 OLS features:")
print(coef_ols.head(5).to_string(float_format="{:.5f}".format))

with open(MODELS_DIR / "ols.pkl", "wb") as f:
    pickle.dump(ols, f)


# ── 3.2 LASSO ────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3.2 LASSO …")
t1 = time.time()

lasso = LASSOModel(feature_names=features)
lasso.fit(X_train, y_train, X_val, y_val)
predictions["LASSO"] = {"val": lasso.predict(X_val), "test": lasso.predict(X_test)}

coef_lasso = lasso.get_coefficients()
coef_lasso.to_csv(config.TABLES_DIR / "lasso_coefficients.csv", header=True)

print(f"  LASSO done in {time.time()-t1:.1f}s  (best α={lasso.best_alpha_})")
print(f"  Val OOS-R²  : {oos_r2(y_val,  predictions['LASSO']['val']):.4f}")
print(f"  Test OOS-R² : {oos_r2(y_test, predictions['LASSO']['test']):.4f}")
nz = (coef_lasso != 0).sum()
print(f"  Non-zero features: {nz} / {len(features)}")
print("  Top-5 LASSO features (non-zero, by |β|):")
print(coef_lasso[coef_lasso != 0].head(5).to_string(float_format="{:.5f}".format))

with open(MODELS_DIR / "lasso.pkl", "wb") as f:
    pickle.dump(lasso, f)


# ── 3.3 Random Forest ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3.3 Random Forest (Gu et al. 2020 hyperparameters) …")
t1 = time.time()

rf = RandomForestModel(
    param_grid={
        "n_estimators":     [300],
        "max_depth":        [3],
        "max_features":     [1/3],
        "min_samples_leaf": [20],
    },
    feature_names=features,
)
rf.fit(X_train, y_train, X_val, y_val)
predictions["RandomForest"] = {"val": rf.predict(X_val), "test": rf.predict(X_test)}

rf_imp = rf.feature_importance()
rf_imp.to_csv(config.TABLES_DIR / "rf_importance.csv", header=True)

print(f"  RF done in {time.time()-t1:.1f}s")
print(f"  Val OOS-R²  : {oos_r2(y_val,  predictions['RandomForest']['val']):.4f}")
print(f"  Test OOS-R² : {oos_r2(y_test, predictions['RandomForest']['test']):.4f}")
print("  Top-5 RF features (MDI):")
print(rf_imp.head(5).to_string(float_format="{:.5f}".format))

with open(MODELS_DIR / "rf.pkl", "wb") as f:
    pickle.dump(rf, f)


# ── 3.4 XGBoost ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3.4 XGBoost (Gu et al. 2020 hyperparameters) …")
t1 = time.time()

xgb_model = XGBoostModel(
    param_grid={
        "n_estimators":     [300],
        "max_depth":        [3],
        "learning_rate":    [0.05],
        "subsample":        [0.8],
        "colsample_bytree": [0.8],
        "reg_lambda":       [1],
    },
    feature_names=features,
)
xgb_model.fit(X_train, y_train, X_val, y_val)
predictions["XGBoost"] = {"val": xgb_model.predict(X_val), "test": xgb_model.predict(X_test)}

xgb_imp = xgb_model.feature_importance(importance_type="gain")
xgb_imp.to_csv(config.TABLES_DIR / "xgb_importance.csv", header=True)

print(f"  XGB done in {time.time()-t1:.1f}s")
print(f"  Val OOS-R²  : {oos_r2(y_val,  predictions['XGBoost']['val']):.4f}")
print(f"  Test OOS-R² : {oos_r2(y_test, predictions['XGBoost']['test']):.4f}")
print("  Top-5 XGB features (gain):")
print(xgb_imp.head(5).to_string(float_format="{:.5f}".format))

with open(MODELS_DIR / "xgb.pkl", "wb") as f:
    pickle.dump(xgb_model, f)


# ── 3.5 EBM ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3.5 EBM …")
t1 = time.time()

ebm = EBMModel(
    param_grid={
        "max_bins":         [128],
        "interactions":     [10],
        "learning_rate":    [0.05],
        "max_rounds":       [5000],
        "min_samples_leaf": [2],
    },
    feature_names=features,
)
ebm.fit(X_train, y_train, X_val, y_val)
predictions["EBM"] = {"val": ebm.predict(X_val), "test": ebm.predict(X_test)}

ebm_imp = ebm.feature_importance()
ebm_imp.to_csv(config.TABLES_DIR / "ebm_importance.csv", header=True)

print(f"  EBM done in {time.time()-t1:.1f}s")
print(f"  Val OOS-R²  : {oos_r2(y_val,  predictions['EBM']['val']):.4f}")
print(f"  Test OOS-R² : {oos_r2(y_test, predictions['EBM']['test']):.4f}")
print("  Top-5 EBM features:")
print(ebm_imp.head(5).to_string(float_format="{:.5f}".format))

with open(MODELS_DIR / "ebm.pkl", "wb") as f:
    pickle.dump(ebm, f)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Predictive performance summary
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("4. Predictive Performance Summary")

results_table = compare_models(y_val, y_test, predictions)
print(results_table.round(4).to_string())
save_comparison_table(results_table)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Temporal OOS R² plot
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("5. Temporal OOS R² (test period) …")

temporal = {}
for name, preds in predictions.items():
    temporal[name] = temporal_oos_r2(y_test, preds["test"], dates_test, freq="Y")

plot_temporal_r2(temporal, save=True)
print(f"  Temporal plot saved.")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Done
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Training complete. Files saved:")
for f in sorted(config.TABLES_DIR.glob("*")):
    print(f"  {f.relative_to(ROOT)}")
for f in sorted(config.FIGURES_DIR.glob("*")):
    print(f"  {f.relative_to(ROOT)}")
for f in sorted(MODELS_DIR.glob("*.pkl")):
    print(f"  {f.relative_to(ROOT)}")
print("=" * 60)
