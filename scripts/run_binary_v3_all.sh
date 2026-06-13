#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/ACVR"
PY="$HOME/ACVR/mamba_acvr/bin/python"

cd "$ROOT"

echo "============================================================"
echo "[SafeEgoNav Binary V3]"
echo "ROOT=$ROOT"
echo "PY=$PY"
echo "============================================================"

if [ ! -x "$PY" ]; then
  echo "[ERROR] Python not found: $PY"
  echo "Need env: ~/ACVR/mamba_acvr/bin/python"
  exit 1
fi

"$PY" - <<'PY'
import sys
mods = ["torch", "torchvision", "PIL"]
for m in mods:
    __import__(m)
print("[OK] imports:", mods)
PY

echo "============================================================"
echo "[RUN ALL 32 V3 EXPERIMENTS]"
echo "============================================================"

"$PY" "$ROOT/acvr_binary_v3_pipeline.py" all \
  --root "$ROOT" \
  --epochs 30 \
  --batch 32 \
  --workers 4 \
  --img-size 224 \
  --lr 2e-4 \
  --weight-decay 1e-4 \
  --grad-clip 1.0 \
  --max-per-gpu 1 \
  --min-free-mb 6000 \
  --poll-sec 15

echo "============================================================"
echo "[DONE]"
echo "============================================================"

echo "Main outputs:"
echo "$ROOT/RESULTS_BINARY_V3/summary.md"
echo "$ROOT/RESULTS_BINARY_V3/all_results.csv"
echo "$ROOT/RESULTS_BINARY_V3/method_summary.csv"
echo "$ROOT/RESULTS_BINARY_V3/best_overall.json"

echo
cat "$ROOT/RESULTS_BINARY_V3/summary.md"
