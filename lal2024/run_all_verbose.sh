#!/usr/bin/env bash
set -Eeuo pipefail
set -x

PROJECT_ROOT="/home/mluser/BRT-FDA/TedNg/alzheimer"
cd "$PROJECT_ROOT"

source "$PROJECT_ROOT/alzheimer/bin/activate"
export PYTHONUNBUFFERED=1

python --version
python -c 'import imblearn, mne, numpy, sklearn, xgboost; print({"numpy": numpy.__version__, "sklearn": sklearn.__version__, "imblearn": imblearn.__version__, "mne": mne.__version__, "xgboost": xgboost.__version__})'

lal2024 --config "$PROJECT_ROOT/lal2024/config.yaml" download
lal2024 --config "$PROJECT_ROOT/lal2024/config.yaml" verify
lal2024 --config "$PROJECT_ROOT/lal2024/config.yaml" extract
lal2024 --config "$PROJECT_ROOT/lal2024/config.yaml" run
lal2024 --config "$PROJECT_ROOT/lal2024/config.yaml" plot

echo "LAL2024_PIPELINE_COMPLETE"
