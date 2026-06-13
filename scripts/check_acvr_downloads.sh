#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/ACVR"

echo "============================================================"
echo "[ACVR CHECK]"
echo "ROOT=$ROOT"
echo "============================================================"

if [ ! -d "$ROOT" ]; then
  echo "[FAIL] ACVR folder not found: $ROOT"
  exit 1
fi

echo
echo "--------------------"
echo "[1] Disk usage"
echo "--------------------"
du -sh "$ROOT"/* 2>/dev/null || true

echo
echo "--------------------"
echo "[2] Top-level files/folders"
echo "--------------------"
find "$ROOT" -maxdepth 2 -print | sed "s|$ROOT|.|" | sort | head -100

echo
echo "============================================================"
echo "[VizWiz_val]"
echo "============================================================"

VIZ="$ROOT/VizWiz_val"

if [ -d "$VIZ" ]; then
  echo "[OK] folder exists: $VIZ"

  echo
  echo "[VizWiz] size:"
  du -sh "$VIZ" || true

  echo
  echo "[VizWiz] image count:"
  find "$VIZ/images" -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) 2>/dev/null | wc -l

  echo
  echo "[VizWiz] annotation/json files:"
  find "$VIZ/annotations" -type f \( -iname "*.json" -o -iname "*.txt" \) 2>/dev/null | sed "s|$ROOT/||" | head -30

  echo
  echo "[VizWiz] sample images:"
  find "$VIZ/images" -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) 2>/dev/null | sed "s|$ROOT/||" | head -10

  echo
  echo "[VizWiz] unzip flags:"
  find "$VIZ" -name "_UNZIPPED" -print 2>/dev/null | sed "s|$ROOT/||" || true
else
  echo "[MISS] VizWiz_val not found"
fi

echo
echo "============================================================"
echo "[BLV-Road-Nav-Accessibility]"
echo "============================================================"

BLV="$ROOT/BLV-Road-Nav-Accessibility"

if [ -d "$BLV" ]; then
  echo "[OK] folder exists: $BLV"

  echo
  echo "[BLV] size:"
  du -sh "$BLV" || true

  echo
  echo "[BLV] total files:"
  find "$BLV" -type f | wc -l

  echo
  echo "[BLV] image/frame count:"
  find "$BLV" -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) | wc -l

  echo
  echo "[BLV] annotation-like files:"
  find "$BLV" -type f \( -iname "*.txt" -o -iname "*.json" -o -iname "*.csv" -o -iname "*.xml" \) | sed "s|$ROOT/||" | head -50

  echo
  echo "[BLV] sample image files:"
  find "$BLV" -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) | sed "s|$ROOT/||" | head -20

  echo
  echo "[BLV] folder structure:"
  find "$BLV" -maxdepth 3 -type d | sed "s|$ROOT/||" | sort | head -80
else
  echo "[MISS] BLV-Road-Nav-Accessibility not found"
fi

echo
echo "============================================================"
echo "[Broken / empty folders]"
echo "============================================================"
find "$ROOT" -type d -empty | sed "s|$ROOT/||" | head -100 || true

echo
echo "============================================================"
echo "[DONE]"
echo "============================================================"
