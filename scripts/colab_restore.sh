#!/usr/bin/env bash
# Restore the project data on a fresh Colab runtime (Drive must already be mounted).
# Usage (from /content/project):  bash scripts/colab_restore.sh
set -euo pipefail
DRIVE=/content/drive/MyDrive/18781_project
cd "$(dirname "$0")/.."

[ -d "$DRIVE" ] || { echo "Drive not mounted: run drive.mount('/content/drive') in the notebook first"; exit 1; }

if [ ! -d l2arctic_release_v5.0 ] || [ ! -d librispeech ]; then
  echo "Extracting data tar (~2 min)..."
  tar -xf "$DRIVE/l2_libri_16k.tar" -C .
fi
python3 split_l2arctic_dual.py > /dev/null
mkdir -p logs runs results
[ -d "$DRIVE/results" ] && cp -r --update=none "$DRIVE/results/." results/ || true
[ -d "$DRIVE/runs" ] && cp -r --update=none "$DRIVE/runs/." runs/ || true

wc -l data/manifest_{train,val,test}_dual.jsonl data/manifest_librispeech_*.jsonl
echo "Restore done. results/: $(ls results | tr '\n' ' ')"
