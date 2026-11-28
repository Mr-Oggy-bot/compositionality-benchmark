# Status and what is left

## Done (2026-11-28)

* Pipeline fixed for Windows, models pinned, all tests pass (`tests/test_core.py`, `tests/smoke_pipeline.py`).
* 240 dev images generated, detected and verified.
* Dev reference labels: **automated vision-language annotator**, blind, in `human/labels/dev_reference.csv`.
  These are *not* human labels; the report says so.
* Gate 1: verifier calibrated and **frozen** (`configs/verifier.json`, hash `cf742f1e`).
  Dev kappa: spatial 0.77, colour 0.67 (CLIP reader), counting 0.34.
  COCO real-image check 0.75 (< 0.80). Counting is reported as *not reliably measurable*
  (pre-declared rule); the thresholds were not re-tuned.
* Design: 300 prompts, SD-1.5 x 4 seeds + SDXL x 1 seed (seed 1, from Kaggle) = 1,500 test images.

## Done (2026-11-29)

* Test images and detections complete (1,200 SD-1.5 + 300 SDXL); verify, score, controls,
  COCO rescore, figures done (`run_post_detect.sh`, log `logs/post_detect.log`).
* 100-image validation sample labelled blind by the **automated annotator** (`human/labels/test_A.csv`,
  `annotator=automated-vlm`), analysed in single-annotator mode (`results/tables/human_validation.json`).
* `report/main.tex` filled with the real numbers. An Overleaf bundle is in `report_overleaf.zip`
  (upload as a new project; `main.tex` is at its top level).

## Still to do (you)

1. Put your names / roll numbers in `\author{...}` in `report/main.tex` (the remaining red marker), then compile.
   The repository URL has been filled in.
2. Optional but better: two people label `human/label_test.html` blind (`test_A.csv`,
   `test_B.csv`), then `python -m compbench.human analyse` and `python -m compbench.figures`,
   and update the validation numbers and the "Deviation" wording in the report.

**Do not present the automated labels as human labels.** The report's validation section already
states the deviation; keep it if the labels are not replaced.
