#!/usr/bin/env bash
# Phase 1 GPU stages that need no human input (dev split only; test waits for Gate 1).
#
#   PYTHON=~/venvs/compbench/Scripts/python.exe bash run_phase1.sh
#
# Every stage resumes, so rerunning after an interruption picks up where it stopped.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1

$PY -m compbench.prompts --check
$PY -m compbench.generate --model sd15 --split dev
$PY -m compbench.generate --model sdxl --split dev --low-vram
$PY -m compbench.generate --model sdxl --split dev --guidance 7.5 --tag g75 --low-vram
$PY -m compbench.detect --split dev --model sd15 --clip
$PY -m compbench.detect --split dev --model sdxl --clip
$PY -m compbench.detect --split dev --model sdxl --tag g75 --clip
$PY -m compbench.verify --split dev
$PY -m compbench.human pages --split dev
echo "Phase 1 GPU work done. Next: label human/label_dev.html -> human/labels/dev_A.csv, then python -m compbench.calibrate"
