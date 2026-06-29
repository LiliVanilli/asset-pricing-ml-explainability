#!/bin/bash
# setup_env.sh
# ─────────────────────────────────────────────────────────────────
# Creates a local Python virtual environment and installs all
# project dependencies. Run once from the project root:
#
#   bash setup_env.sh
#
# After this, VS Code will auto-detect the .venv and offer to
# select it as the Python interpreter.
# ─────────────────────────────────────────────────────────────────

set -e   # exit on any error

echo "=== Seminar ML Asset Pricing – Environment Setup ==="
echo ""

# ── Check Python version ─────────────────────────────────────────
PYTHON=$(command -v python3 || command -v python)
if [ -z "$PYTHON" ]; then
    echo "ERROR: Python not found. Please install Python 3.10+ first."
    exit 1
fi

PYVER=$($PYTHON --version 2>&1)
echo "Using: $PYVER at $PYTHON"
echo ""

# ── Create virtual environment ───────────────────────────────────
if [ -d ".venv" ]; then
    echo ".venv already exists — skipping creation."
else
    echo "Creating virtual environment in .venv/ …"
    $PYTHON -m venv .venv
    echo "Done."
fi

# ── Activate ─────────────────────────────────────────────────────
source .venv/bin/activate
echo "Activated: $(which python)"
echo ""

# ── Upgrade pip ──────────────────────────────────────────────────
echo "Upgrading pip …"
pip install --upgrade pip -q

# ── Install dependencies ─────────────────────────────────────────
echo "Installing requirements (this may take 2–5 minutes) …"
pip install -r requirements.txt

echo ""
echo "=== Setup complete! ==="
echo ""
echo "Next steps:"
echo "  1. Open this folder in VS Code:  code ."
echo "  2. VS Code will detect .venv — click 'Yes' when prompted to select it."
echo "  3. Open notebooks/main_analysis.ipynb and select the .venv kernel."
echo "  4. Run the training script:  python run_training.py"
echo ""
echo "To activate the environment manually in the future:"
echo "  source .venv/bin/activate"
