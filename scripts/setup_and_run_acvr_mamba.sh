#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/ACVR"
MAMBA="$HOME/bin/micromamba"
ENV="$ROOT/mamba_acvr"
PY="$ENV/bin/python"

cd "$ROOT"

echo "============================================================"
echo "[ACVR] clean mamba env"
echo "ROOT=$ROOT"
echo "ENV=$ENV"
echo "============================================================"

# ------------------------------------------------------------
# 1) Install micromamba locally
# ------------------------------------------------------------
if [ ! -x "$MAMBA" ]; then
  echo "[SETUP] installing micromamba to $MAMBA"
  mkdir -p "$HOME/bin" /tmp/micromamba_acvr

  if command -v curl >/dev/null 2>&1; then
    curl -L "https://micro.mamba.pm/api/micromamba/linux-64/latest" -o /tmp/micromamba_acvr/micromamba.tar.bz2
  else
    wget -O /tmp/micromamba_acvr/micromamba.tar.bz2 "https://micro.mamba.pm/api/micromamba/linux-64/latest"
  fi

  tar -xjf /tmp/micromamba_acvr/micromamba.tar.bz2 -C /tmp/micromamba_acvr bin/micromamba
  mv /tmp/micromamba_acvr/bin/micromamba "$MAMBA"
  chmod +x "$MAMBA"
else
  echo "[SKIP] micromamba exists: $MAMBA"
fi

# ------------------------------------------------------------
# 2) Create clean env
# ------------------------------------------------------------
if [ ! -x "$PY" ]; then
  echo "[SETUP] creating clean ACVR env"

  "$MAMBA" create -y -p "$ENV" \
    -c pytorch -c nvidia -c conda-forge \
    python=3.10 \
    numpy=1.26 \
    pytorch \
    torchvision \
    pytorch-cuda=12.1 \
    opencv \
    pillow \
    pyyaml \
    tqdm \
    pandas \
    scipy \
    matplotlib \
    requests \
    psutil \
    py-cpuinfo \
    seaborn \
    packaging

  "$PY" -m pip install --no-cache-dir --no-deps \
    "ultralytics==8.3.40" \
    "ultralytics-thop==2.0.13"
else
  echo "[SKIP] env exists: $ENV"
fi

# ------------------------------------------------------------
# 3) Check imports
# ------------------------------------------------------------
echo "============================================================"
echo "[CHECK] imports"
echo "============================================================"

"$PY" - <<'PY'
import sys
print("[PY]", sys.executable)

import numpy as np
print("[numpy]", np.__version__)

import torch
print("[torch]", torch.__version__)
print("[cuda available]", torch.cuda.is_available())
if torch.cuda.is_available():
    print("[gpu]", torch.cuda.get_device_name(0))

from ultralytics import YOLO
print("[ultralytics] OK")
PY

# ------------------------------------------------------------
# 4) Run ACVR pipeline with dynamic GPU scheduling
# ------------------------------------------------------------
echo "============================================================"
echo "[RUN] ACVR minimal pipeline"
echo "============================================================"

if [ ! -f "$ROOT/acvr_minimal_pipeline.py" ]; then
  echo "[ERROR] $ROOT/acvr_minimal_pipeline.py not found."
  echo "Сначала нужен файл pipeline из прошлого блока."
  exit 1
fi

"$PY" "$ROOT/acvr_minimal_pipeline.py" prepare \
  --root "$ROOT" \
  --force-prepare

"$PY" "$ROOT/acvr_minimal_pipeline.py" make-jobs \
  --root "$ROOT"

"$PY" "$ROOT/acvr_minimal_pipeline.py" reset-failed \
  --root "$ROOT" || true

"$PY" "$ROOT/acvr_minimal_pipeline.py" launch \
  --root "$ROOT" \
  --epochs 30 \
  --imgsz 640 \
  --batch 8 \
  --workers 4 \
  --patience 10 \
  --max-per-gpu 1 \
  --min-free-mb 16000 \
  --poll-sec 20

"$PY" "$ROOT/acvr_minimal_pipeline.py" aggregate \
  --root "$ROOT"

"$PY" "$ROOT/acvr_minimal_pipeline.py" status \
  --root "$ROOT"

echo "============================================================"
echo "[DONE]"
echo "============================================================"
echo "Results:"
echo "$ROOT/RESULTS/all_results.csv"
echo "$ROOT/RESULTS/main_eval_table.csv"
echo "$ROOT/RESULTS/detector_table.csv"
echo "$ROOT/RESULTS/summary.md"

du -sh "$ROOT"/* || true
