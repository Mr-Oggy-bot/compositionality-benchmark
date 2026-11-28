#!/usr/bin/env bash
# Background helper for the Kaggle SDXL seed-0 jobs (uses the Kaggle CLI token in ~/.kaggle).
#   compbench-sdxl-seed0   (prompts 150-299) -> kaggle/sdxl_seed0_kaggle.zip
#   compbench-sdxl-seed0b  (prompts  78-149) -> kaggle/sdxl_seed0b_kaggle.zip
# run_gpu_queue.sh merges the zips. (Seed 1 came from notebookaaacd104e7 and is already merged.)
set -uo pipefail
cd "$(dirname "$0")/.."
K="python -m kaggle"
log() { echo "$(date +%H:%M) $*"; }
status() { $K kernels status "$1" 2>&1 | grep -oE 'KernelWorkerStatus\.[A-Z_]+' | sed 's/.*\.//'; }
handle() {   # kernel zipname
  local s last=""
  while true; do
    s=$(status "$1")
    [[ "$s" != "$last" ]] && log "$1: $s" && last=$s
    case "$s" in COMPLETE|ERROR|CANCEL_REQUESTED|CANCEL_ACKNOWLEDGED) break;; esac
    sleep 120
  done
  [[ "$s" == COMPLETE ]] && python kaggle/fetch_output.py "$1" "$2" kaggle && log "ready kaggle/$2"
}
handle yoooooo0o0o/compbench-sdxl-seed0  sdxl_seed0_kaggle.zip &
handle yoooooo0o0o/compbench-sdxl-seed0b sdxl_seed0b_kaggle.zip &
wait
log "autopilot done"
