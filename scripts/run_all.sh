#!/usr/bin/env bash
# Rebuild everything from the raw VED archives (about 10 minutes on an M1 laptop).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY scripts/01_prepare_data.py      # stream VED, petrol cars only, 1 Hz
$PY scripts/02_build_features.py    # clean, features, split by car
$PY scripts/03_train_fuel_nn.py     # MLP vs linear regression (with / without MAF)
$PY scripts/04_fuzzy_models.py      # Mamdani, ANFIS, model comparison
$PY scripts/05_evaluate.py          # coach every test trip, audit sheet, summary
.venv/bin/pytest -q tests
