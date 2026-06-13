#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/ACVR"
mkdir -p "$ROOT"
cd "$ROOT"

echo "============================================================"
echo "[ACVR] public-only dataset download, no pip, no HF, no numpy"
echo "ROOT=$ROOT"
echo "============================================================"

need_cmd () {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "[ERROR] command not found: $1"
    echo "Install it, e.g.: sudo apt install -y $1"
    exit 1
  fi
}

need_cmd wget
need_cmd unzip

echo
echo "============================================================"
echo "[1/2] VizWiz VQA validation split"
echo "============================================================"

mkdir -p "$ROOT/VizWiz_val/zips"
mkdir -p "$ROOT/VizWiz_val/images"
mkdir -p "$ROOT/VizWiz_val/annotations"

cd "$ROOT/VizWiz_val/zips"

if [ ! -f val.zip ]; then
  wget -c "https://vizwiz.cs.colorado.edu/VizWiz_final/images/val.zip" -O val.zip
else
  echo "[SKIP] val.zip exists"
fi

if [ ! -f Annotations.zip ]; then
  wget -c "https://vizwiz.cs.colorado.edu/VizWiz_final/vqa_data/Annotations.zip" -O Annotations.zip
else
  echo "[SKIP] Annotations.zip exists"
fi

cd "$ROOT/VizWiz_val"

if [ ! -f images/_UNZIPPED ]; then
  echo "[UNZIP] VizWiz val images"
  unzip -q -o zips/val.zip -d images
  touch images/_UNZIPPED
else
  echo "[SKIP] VizWiz images already extracted"
fi

if [ ! -f annotations/_UNZIPPED ]; then
  echo "[UNZIP] VizWiz annotations"
  unzip -q -o zips/Annotations.zip -d annotations
  touch annotations/_UNZIPPED
else
  echo "[SKIP] VizWiz annotations already extracted"
fi

# экономим место
rm -f "$ROOT/VizWiz_val/zips/val.zip" "$ROOT/VizWiz_val/zips/Annotations.zip"

echo
echo "============================================================"
echo "[2/2] BLV-Road-Nav-Accessibility public GitHub dataset"
echo "============================================================"

cd "$ROOT"

if [ ! -d "$ROOT/BLV-Road-Nav-Accessibility" ]; then
  wget -c "https://github.com/Shohan29531/BLV-Road-Nav-Accessibility/archive/refs/heads/master.zip" -O BLV-Road-Nav-Accessibility.zip
  unzip -q -o BLV-Road-Nav-Accessibility.zip
  rm -f BLV-Road-Nav-Accessibility.zip
  mv BLV-Road-Nav-Accessibility-master BLV-Road-Nav-Accessibility
else
  echo "[SKIP] BLV-Road-Nav-Accessibility exists"
fi

cat > "$ROOT/README_ACVR_PUBLIC_DATA.txt" <<EOF
ACVR public-only compact datasets

Downloaded:
1) VizWiz_val
   - official VizWiz validation images
   - official VQA annotations
   - blind-user VQA generalization

2) BLV-Road-Nav-Accessibility
   - public GitHub dataset
   - video frames and ground-truth annotations
   - BLV navigation-relevant objects

Skipped:
- GuideDog: gated HuggingFace dataset, requires token/login.
- Urban Risk-Aware Navigation VQA: no direct public download link found.
- SANPO/BDD100K/Mapillary: too large for compact setup.
EOF

echo
echo "============================================================"
echo "[DONE]"
echo "============================================================"
du -sh "$ROOT"/* || true

echo
echo "Useful files:"
find "$ROOT" -maxdepth 3 -type f | sed "s|$ROOT/||" | head -80
