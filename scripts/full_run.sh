#!/bin/bash
# Full experiment: all training images, 5 epochs, seeds 42/43/44, then explanation calibration/evaluation.
cd "$(dirname "$0")/.."
set -o pipefail
echo "START $(date)"
caffeinate -i .venv/bin/python scripts/run_all.py --compare --skip-download 2>&1 | tee outputs/results/full_run.log
echo "RUN_ALL_EXIT $? $(date)"
caffeinate -i .venv/bin/python scripts/eval_explanations.py --latency 20 2>&1 | tee outputs/results/full_eval_explain.log
echo "EVAL_EXPLAIN_EXIT $? $(date)"
