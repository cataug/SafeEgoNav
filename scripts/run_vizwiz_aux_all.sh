#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/ACVR"
PY="$HOME/ACVR/mamba_acvr/bin/python"
CACHE="$ROOT/hf_cache"

cd "$ROOT"

echo "============================================================"
echo "[VizWiz Auxiliary VQA Series]"
echo "ROOT=$ROOT"
echo "PY=$PY"
echo "CACHE=$CACHE"
echo "============================================================"

if [ ! -x "$PY" ]; then
  echo "[ERROR] Python env not found: $PY"
  exit 1
fi

mkdir -p "$CACHE"

export HF_HOME="$CACHE"
export TRANSFORMERS_CACHE="$CACHE/transformers"
export HF_HUB_CACHE="$CACHE/hub"
export TOKENIZERS_PARALLELISM=false

echo "============================================================"
echo "[1] Check/install dependencies"
echo "============================================================"

"$PY" -m pip install --no-cache-dir -U \
  "transformers==4.44.2" \
  "accelerate" \
  "safetensors" \
  "sentencepiece" \
  "protobuf" \
  "pandas" \
  "tqdm" \
  "Pillow"

"$PY" - <<'PY'
mods = ["torch", "transformers", "PIL", "tqdm"]
for m in mods:
    __import__(m)
print("[OK] imports:", mods)
PY

echo "============================================================"
echo "[2] Run VizWiz auxiliary runs]"
echo "============================================================"

"$PY" "$ROOT/vizwiz_aux_pipeline.py" all \
  --root "$ROOT" \
  --batch 16 \
  --max-new-tokens 12 \
  --device auto \
  --gpu 0 \
  --max-samples 0 \
  --resume

echo "============================================================"
echo "[DONE]"
echo "============================================================"

echo "Main outputs:"
echo "$ROOT/RESULTS_VIZWIZ_AUX/summary.md"
echo "$ROOT/RESULTS_VIZWIZ_AUX/vizwiz_aux_results.csv"
echo "$ROOT/RESULTS_VIZWIZ_AUX/best_soft_accuracy.json"
echo "$ROOT/RESULTS_VIZWIZ_AUX/best_relaxed_accuracy.json"
echo

cat "$ROOT/RESULTS_VIZWIZ_AUX/summary.md"
