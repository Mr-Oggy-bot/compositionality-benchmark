#!/usr/bin/env bash
# CPU stages that run once the GPU queue has written all test detections (Phase 3 + Phase 4 setup).
# Waits for the "TEST DATA COMPLETE" line in logs/gpu_queue.log, then:
#   verify -> score -> controls -> COCO rescore -> validation sample (ONCE) -> label page -> audit -> figures
# The reference labelling of human/label_test.html and `python -m compbench.human analyse` follow.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1

until grep -q "STAGE: TEST DATA COMPLETE" logs/gpu_queue.log; do
  if grep -q "Traceback" logs/gpu_queue.log; then echo "GPU queue failed; not scoring."; exit 1; fi
  sleep 60
done

set -e
$PY -m compbench.prompts --check
$PY -m compbench.verify --split test
$PY -m compbench.score --split test
$PY -m compbench.controls --split test || echo "controls exit $? (see results/tables/controls_test.json)"
$PY -m compbench.coco_check score || true
[[ -f human/validation_sample.csv ]] || $PY -m compbench.human sample
$PY -m compbench.human pages
$PY -m compbench.human audit
$PY -m compbench.figures
echo "=== CPU STAGES DONE: label human/label_test.html, then python -m compbench.human analyse ==="
