#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export PYTHONPATH="$SCRIPT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

python -m mlinaric2026.cli --config config.yaml verify
python -m mlinaric2026.cli --config config.yaml extract 2>&1 | tee extract.log
python -m mlinaric2026.cli --config config.yaml base 2>&1 | tee base.log
python -m mlinaric2026.cli --config config.yaml stack 2>&1 | tee stack.log

