#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/ACVR"
PY="$HOME/ACVR/mamba_acvr/bin/python"

cd "$ROOT"

echo "============================================================"
echo "[ACVR WEAK-LABEL PIPELINE]"
echo "PY=$PY"
echo "ROOT=$ROOT"
echo "============================================================"

"$PY" - <<'PY'
import sys
print("[PY]", sys.executable)
import numpy as np
print("[numpy]", np.__version__)
import torch
print("[torch]", torch.__version__, "cuda=", torch.cuda.is_available())
if torch.cuda.is_available():
    print("[gpu]", torch.cuda.get_device_name(0))
import torchvision
print("[torchvision]", torchvision.__version__)
PY

"$PY" acvr_weak_pipeline.py all \
  --root "$ROOT" \
  --epochs 25 \
  --batch 32 \
  --workers 4 \
  --img-size 224 \
  --lr 3e-4 \
  --max-per-gpu 1 \
  --min-free-mb 6000 \
  --poll-sec 15 \
  --uncertainty-threshold 0.55

echo "============================================================"
echo "[DONE]"
echo "Results:"
echo "$ROOT/RESULTS_WEAK/all_results.csv"
echo "$ROOT/RESULTS_WEAK/main_eval_table.csv"
echo "$ROOT/RESULTS_WEAK/classifier_table.csv"
echo "$ROOT/RESULTS_WEAK/summary.md"
echo "============================================================"

du -sh "$ROOT"/prepared_weak "$ROOT"/EXPERIMENTS_WEAK "$ROOT"/RESULTS_WEAK 2>/dev/null || true
