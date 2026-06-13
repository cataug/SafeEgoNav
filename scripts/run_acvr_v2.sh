#!/usr/bin/env bash
set -euo pipefail

cd ~/ACVR

PY="$HOME/ACVR/mamba_acvr/bin/python"

echo "============================================================"
echo "[ACVR V2]"
echo "PY=$PY"
echo "============================================================"

"$PY" acvr_v2_risk_pipeline.py \
  --root "$HOME/ACVR" \
  --variants tiny,small \
  --seeds 42,43,44 \
  --epochs 35 \
  --batch 32 \
  --workers 4 \
  --img-size 224 \
  --lr 2e-4 \
  --uncertainty-thr 0.45

echo "============================================================"
echo "[DONE V2]"
echo "============================================================"
cat ~/ACVR/RESULTS_WEAK_V2/summary.md
echo
echo "Files:"
echo "~/ACVR/RESULTS_WEAK_V2/classifier_v2_table.csv"
echo "~/ACVR/RESULTS_WEAK_V2/safeegonav_v2_summary.json"
echo "~/ACVR/RESULTS_WEAK_V2/safeegonav_v2_predictions.csv"
echo "~/ACVR/RESULTS_WEAK_V2/summary.md"
