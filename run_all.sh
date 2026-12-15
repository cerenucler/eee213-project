#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

mkdir -p results figures

python -u code/numerical.py 2>&1 | tee results/numerical_output.txt
python -u code/data_audit.py 2>&1 | tee results/data_audit_output.txt
python -u code/model.py 2>&1 | tee results/model_cv_output.txt
python -u code/verify_linear.py 2>&1 | tee results/linear_verification.txt
python -u code/final_evaluation.py 2>&1 | tee results/final_test_output.txt
python -u code/diagnostics.py 2>&1 | tee results/diagnostics_output.txt

echo "PASS: All final project scripts completed."
