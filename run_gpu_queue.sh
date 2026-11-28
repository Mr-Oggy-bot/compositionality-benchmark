#!/usr/bin/env bash
# Remaining GPU work (recovery plan, 2026-11-28 evening). Resumable: rerun after any stop.
#
#   PYTHON=~/venvs/compbench/Scripts/python.exe bash run_gpu_queue.sh >> logs/gpu_queue.log 2>&1
#
# Test design: 300 prompts; SD-1.5 seeds 0-3, SDXL seeds 0-1 (1,800 images).
# State: SD-1.5 images done; SDXL seed 1 (Kaggle) merged; SDXL seed 0 prompts 0-77 done (laptop).
# Kaggle jobs (kaggle/autopilot.sh downloads them): seed 0 prompts 150-299 -> sdxl_seed0_kaggle.zip,
# prompts 78-149 -> sdxl_seed0b_kaggle.zip. Merging skips images that already exist, and every
# part has a local fallback, so the queue never depends on Kaggle.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
step() { echo "=== STAGE: $* ==="; }
merge_zips() {
  for z in kaggle/sdxl_seed0b_kaggle.zip kaggle/sdxl_seed0_kaggle.zip; do
    [[ -f "$z" ]] && $PY -m compbench.merge_images --zip "$z" --split test --model sdxl
  done
  return 0
}
wait_for() {   # wait_for <minutes> <file>: until it exists, kaggle/NO_KAGGLE exists, or timeout
  for _ in $(seq 1 "$1"); do
    [[ -f "$2" || -f kaggle/NO_KAGGLE ]] && return
    sleep 60
  done
}

$PY -m compbench.prompts --check

step "SD-1.5 detection"
while powershell -NoProfile -c "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ? { \$_.CommandLine -match 'compbench.detect --split test --model sd15' }) { exit 0 } else { exit 1 }"; do
  sleep 60   # a standalone SD-1.5 detection run is still writing the cache
done
$PY -m compbench.detect --split test --model sd15 --with-shuffle --clip

step "SDXL seed 0 prompts 78-149 (laptop, unless Kaggle delivered them)"
merge_zips
$PY -m compbench.generate --model sdxl --split test --low-vram --seeds 0 --range 78:150

step "SDXL seed 0 prompts 150-299 from Kaggle, then local remainder"
merge_zips
wait_for 60 kaggle/sdxl_seed0_kaggle.zip
merge_zips
$PY -m compbench.generate --model sdxl --split test --low-vram --seeds 0 1

step "SDXL detection"
$PY -m compbench.detect --split test --model sdxl --with-shuffle --clip
step "TEST DATA COMPLETE"

step "fixed-guidance dev check"
$PY -m compbench.generate --model sdxl --split dev --guidance 7.5 --tag g75 --low-vram
$PY -m compbench.detect --split dev --model sdxl --tag g75 --clip
step "ALL GPU WORK DONE"
