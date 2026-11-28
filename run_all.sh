#!/usr/bin/env bash
# Regenerate every table and figure from the frozen artefacts (Gate 5, C5).
#
#   bash run_all.sh            # CPU stages only: verify -> score -> controls -> human -> figures
#   bash run_all.sh --gpu      # also (re)run generation + detection (resumable; skips finished work)
#
# Requires: prompts frozen (data/prompts/prompts.lock.json) and configs/verifier.json frozen.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

$PY -m compbench.prompts --check

if [[ "${1:-}" == "--gpu" ]]; then
  for split in dev test; do
    $PY -m compbench.generate --model sd15 --split $split
    $PY -m compbench.generate --model sdxl --split $split --low-vram
    for m in sd15 sdxl; do
      $PY -m compbench.detect --split $split --model $m --with-shuffle --clip
    done
  done
  [[ -f data/coco_check/items.jsonl ]] && $PY -m compbench.coco_check detect
fi

$PY -m compbench.verify --split dev
$PY -m compbench.verify --split test
$PY -m compbench.score --split test
[[ -f data/detections/coco_check.jsonl ]] && $PY -m compbench.coco_check score
$PY -m compbench.controls --split test          # exits non-zero if the mirror control fails
if [[ -f human/labels/test_A.csv && -f human/labels/test_B.csv ]]; then
  $PY -m compbench.human analyse
fi
$PY -m compbench.figures
echo "All tables in results/tables, figures in results/figures."
