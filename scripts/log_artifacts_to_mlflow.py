"""
scripts/log_artifacts_to_mlflow.py
====================================
Enhances existing MLflow parent runs with:
  - Artifacts: all figures, model_comparison.csv, joblib model files
  - Best hyperparams on parent run (RF, XGB, EBM, LASSO)
  - Tag: final=true on the latest run per model

Run once after training:
    cd code && python scripts/log_artifacts_to_mlflow.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

import mlflow
import joblib
import pandas as pd
import config

# ── Setup ────────────────────────────────────────────────────────────────────

mlflow.set_tracking_uri(f"sqlite:///{config.BASE_DIR / 'mlflow.db'}")
client = mlflow.tracking.MlflowClient()
exp = client.get_experiment_by_name("asset_pricing_ml")

MODEL_NAMES   = ["OLS", "LASSO", "RandomForest", "XGBoost", "EBM"]
MODEL_FILES   = {
    "OLS":          config.MODELS_DIR / "ols.joblib",
    "LASSO":        config.MODELS_DIR / "lasso.joblib",
    "RandomForest": config.MODELS_DIR / "rf.joblib",
    "XGBoost":      config.MODELS_DIR / "xgb.joblib",
    "EBM":          config.MODELS_DIR / "ebm.joblib",
}

# ── Find latest finished run per model ───────────────────────────────────────

all_runs = client.search_runs(
    exp.experiment_id,
    order_by=["start_time DESC"],
)

latest_per_model = {}
for run in all_runs:
    name = run.info.run_name
    if name in MODEL_NAMES and name not in latest_per_model:
        if run.info.status == "FINISHED":
            latest_per_model[name] = run

print(f"Found {len(latest_per_model)} finished parent runs:")
for name, run in latest_per_model.items():
    print(f"  {name}: {run.info.run_id[:8]}  metrics={list(run.data.metrics.keys())}")

# ── Log artifacts and extra params to each parent run ────────────────────────

figures_dir = config.FIGURES_DIR
tables_dir  = config.TABLES_DIR

for model_name, run in latest_per_model.items():
    run_id = run.info.run_id
    print(f"\n[{model_name}] Enhancing run {run_id[:8]} ...")

    # Tag as the canonical final run
    client.set_tag(run_id, "final", "true")
    client.set_tag(run_id, "stage", "production")

    # Log model joblib as artifact
    model_file = MODEL_FILES.get(model_name)
    if model_file and model_file.exists():
        client.log_artifact(run_id, str(model_file), artifact_path="model")
        print(f"  ✓ logged {model_file.name}")

    # Log model_comparison.csv
    csv_path = tables_dir / "model_comparison.csv"
    if csv_path.exists():
        client.log_artifact(run_id, str(csv_path), artifact_path="tables")

    # Log consistency_report.csv
    cons_path = tables_dir / "consistency_report.csv"
    if cons_path.exists():
        client.log_artifact(run_id, str(cons_path), artifact_path="tables")

    # Log all figures as artifacts
    for fig_path in sorted(figures_dir.glob("*.pdf")):
        client.log_artifact(run_id, str(fig_path), artifact_path="figures")
        print(f"  ✓ figure: {fig_path.name}")

    # Load best hyperparams from joblib and log to parent run
    if model_file and model_file.exists():
        obj = joblib.load(model_file)
        model_obj = obj[0] if isinstance(obj, tuple) else obj
        best_params = getattr(model_obj, "best_params_", None)
        if best_params:
            for k, v in best_params.items():
                client.log_param(run_id, f"best_{k}", v)
            print(f"  ✓ logged best_params: {best_params}")

    print(f"  [done]")

# ── Print final summary table ─────────────────────────────────────────────────

print("\n" + "=" * 70)
print("FINAL RESULTS SUMMARY")
print("=" * 70)

csv = pd.read_csv(tables_dir / "model_comparison.csv", index_col=0)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")
print(csv.to_string())
print("\nMLflow UI: http://127.0.0.1:5000")
print("=" * 70)
