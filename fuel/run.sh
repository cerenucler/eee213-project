#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results figures
export PYTHONDONTWRITEBYTECODE=1
python -u study.py "${1:?Supply absolute path to original CSV}" | tee results/log.txt
python -u diagnostics.py "$1" | tee results/diagnostics.txt
