#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/ACVR"
PY="$HOME/ACVR/mamba_acvr/bin/python"

cd "$ROOT"

echo "============================================================"
echo "[S9] VizWiz generalization"
echo "PY=$PY"
echo "ROOT=$ROOT"
echo "============================================================"

"$PY" acvr_vizwiz_eval.py \
  --root "$ROOT" \
  --variant tiny \
  --seed 42 \
  --batch 64 \
  --img-size 224 \
  --uncertainty-threshold 0.55

echo "============================================================"
echo "[DONE]"
echo "============================================================"
echo "$ROOT/RESULTS_WEAK/vizwiz_generalization.csv"
echo "$ROOT/RESULTS_WEAK/vizwiz_summary.json"
echo "$ROOT/RESULTS_WEAK/vizwiz_examples.md"
