#!/usr/bin/env bash
# Fast-plan CPU stages after test detection (1,500 images: SD-1.5 x4 seeds, SDXL seed 1).
set -uo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-$HOME/venvs/compbench/Scripts/python.exe}
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
set -e
$PY -m compbench.prompts --check
$PY -m compbench.verify --split test
$PY -m compbench.score --split test
$PY -m compbench.controls --split test || echo "controls exit $?"
$PY -m compbench.coco_check score || true
[[ -f human/validation_sample.csv ]] || $PY -m compbench.human sample
$PY -m compbench.human pages
$PY -m compbench.human audit || echo "audit exit $?"
$PY -m compbench.figures || echo "figures exit $?"
echo "=== POST-DETECT DONE ==="
