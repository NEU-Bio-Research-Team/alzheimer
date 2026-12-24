#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:src"
python -m cai2026.cli --config config.yaml verify
python -m cai2026.cli --config config.yaml extract 2>&1 | tee logs/extract.log
python -m cai2026.cli --config config.yaml audit 2>&1 | tee logs/audit.log
python -m cai2026.cli --config config.yaml statistics 2>&1 | tee logs/statistics.log
python -m cai2026.cli --config config.yaml plot-features 2>&1 | tee logs/feature_plots.log
python -m cai2026.cli --config config.yaml ml --protocol audited 2>&1 | tee logs/ml_audited.log
python -m cai2026.cli --config config.yaml ml --protocol paper_style 2>&1 | tee logs/ml_paper_style.log
python -m cai2026.cli --config config.yaml plot --protocol audited
python -m cai2026.cli --config config.yaml plot --protocol paper_style
python -m cai2026.cli --config config.yaml interpret --feature-group combined --strategy lasso --classifier gnb 2>&1 | tee logs/shap.log

