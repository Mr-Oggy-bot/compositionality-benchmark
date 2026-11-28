# P41 — A Compositionality Benchmark for Text-to-Image Models

*Does the image do what the prompt says, and can a detector be trusted to judge it?*

This repository implements the UCS532 proposal. It tests SD-1.5 and SDXL on 300 frozen
prompts (100 counting, 100 colour binding, 100 spatial), generating 4 seeds per prompt for SD-1.5 and 1 for SDXL
(compute-limited; see report), 1,500 images in all. A GroundingDINO + SAM verifier gives each image a
pass / fail / uncertain verdict and a reason. The verifier is checked against a single
automated vision--language reference annotator in the current run. The planned validation
with two blind human annotators remains future work.

The repository includes source code, frozen prompts and configurations, reference labels,
verdicts, result tables and figures, and the LaTeX report with its Overleaf upload bundle.
Generated image datasets, detection caches, local logs, and Kaggle transfer archives are
excluded from Git. Images, caches, and logs can be downloaded separately from the data
release below. Restore these before running the CPU pipeline on a fresh clone. The report
bundle can be compiled independently using the included figures and tables.

## Download experiment data

[Experiment data v1](https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/tag/data-v1)
contains three ZIP archives and a checksum file. No Kaggle notebooks or Kaggle transfer
archives are included in these data downloads.

| Download | Contents after extraction |
|---|---|
| [images.zip](https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/images.zip) | `data/images/` (development and test images, generation manifests, and retained partial runs) and `data/coco_check/` (COCO check images and item list) |
| [detection-caches.zip](https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/detection-caches.zip) | `data/detections/` (five development, test, and COCO detection caches) |
| [logs.zip](https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/logs.zip) | `logs/` (nine pipeline execution logs) |
| [SHA256SUMS.txt](https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/SHA256SUMS.txt) | SHA-256 checksums for the three ZIP archives |

The exact download sizes, file counts, and checksums are recorded in
[`data/RELEASE_MANIFEST.json`](data/RELEASE_MANIFEST.json).

From the repository root, using Git Bash or Linux:

```bash
curl --fail --location --output images.zip https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/images.zip
curl --fail --location --output detection-caches.zip https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/detection-caches.zip
curl --fail --location --output logs.zip https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/logs.zip
curl --fail --location --output SHA256SUMS.txt https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/SHA256SUMS.txt
sha256sum --check SHA256SUMS.txt
python -m zipfile -e images.zip .
python -m zipfile -e detection-caches.zip .
python -m zipfile -e logs.zip .
```

Extract into the repository root so the archives restore the paths used by the code. The
image archive includes extra and partial runs retained for provenance; the report specifies
which runs contribute to its results. Keep the frozen configuration when reproducing the
reported tables.

## Layout

```
compbench/
  vocab.py, prompts.py   O1  prompt suite: mirrored, difficulty-stratified, frozen by SHA-256
  generate.py            GPU resumable generation; logs seed, SHA-256, settings, versions
  detect.py              GPU GroundingDINO (noun-only) + SAM masks -> detection cache
  boxes.py, colour.py,   O2  deterministic rules: NMS / group-box / part suppression,
  rules.py, verify.py        count, HSV colour inside the mask, box geometry (CPU)
  calibrate.py           N5  thresholds tuned on dev labels only, then frozen (Gate 1)
  stats.py, score.py     O3  strict acc., upper bound, pass@4, cluster bootstrap, paired test, H1-H4
  controls.py            6.4 mirror consistency, prompt shuffle, seed spread
  coco_check.py          6.4 real-image check on 60 COCO val images (>= 80%)
  human.py               O4/O5 stratified sample, blind labelling pages, kappa, differential error, H5
  annotate_page.py       self-contained HTML labelling tool (no server needed)
  figures.py             Figs 3-7
configs/verifier.json    all thresholds (start values until calibrate.py freezes them)
configs/generation.json  models, resolutions, guidance, steps
data/prompts/            test.jsonl (300), dev.jsonl (30), shuffle_map.json, prompts.lock.json
human/GUIDELINES.md      annotation guideline
tests/                   unit tests + synthetic end-to-end smoke test
run_all.sh               regenerates every table and figure
```

The detection stage caches raw boxes (score ≥ 0.15) and **sparse HSV histograms** of each
SAM mask. Every threshold in `configs/verifier.json` (τ_low/τ_high, margin c, HSV cut-offs,
share thresholds, colour reader) can therefore be recalibrated on CPU in seconds, without
running the GPU again. Each verdict records the config hash.

## Setup

```bash
python -m pip install -r requirements.txt          # install a CUDA build of torch first (see file)
python tests/test_core.py                          # unit tests (CPU)
python tests/smoke_pipeline.py                     # full pipeline on synthetic data (CPU)
```

An RTX 4060 (8 GB) runs SD-1.5 directly. Run SDXL with `--low-vram` (CPU offload + VAE
tiling). A free Colab/Kaggle T4 also works: copy the repo, `pip install -r requirements.txt`,
and run the same commands. Every GPU stage resumes where it stopped.

## Runbook (follows the proposal's gates)

**Phase 1 — Weeks 3–4 → Gate 1 (config frozen)**
```bash
python -m compbench.prompts                        # already done: suite frozen, lock written
python -m compbench.generate --model sd15 --split dev
python -m compbench.generate --model sdxl --split dev --low-vram
python -m compbench.generate --model sdxl --split dev --guidance 7.5 --tag g75 --low-vram   # fixed-guidance check
python -m compbench.detect --split dev --model sd15 --clip
python -m compbench.detect --split dev --model sdxl --clip
python -m compbench.verify --split dev
python -m compbench.human pages --split dev        # label the 240 dev images -> human/labels/dev_A.csv
python -m compbench.calibrate                      # picks thresholds + HSV vs CLIP reader, FREEZES config
# COCO real-image check (download annotations_trainval2017.zip from cocodataset.org first)
python -m compbench.coco_check build --ann path/to/instances_val2017.json
python -m compbench.coco_check detect && python -m compbench.coco_check score   # must be >= 0.80
```
*Gate 1 check:* `prompts --check` reports OK, `configs/verifier.json` has `"frozen": true`,
and the COCO check is ≥ 0.80.

**Phase 2 — Weeks 4–5 → Gate 2 (images logged)**
```bash
python -m compbench.generate --model sd15 --split test
python -m compbench.generate --model sdxl --split test --low-vram      # fallback: --seeds 0 1
```
**Phase 3 — Weeks 5–6 → Gate 3 (Week-6 checkpoint)**
```bash
python -m compbench.detect --split test --model sd15 --with-shuffle
python -m compbench.detect --split test --model sdxl --with-shuffle
python -m compbench.verify --split test
python -m compbench.score --split test             # results/tables/test_results.md (+ .csv, .tex)
python -m compbench.controls --split test          # mirror failure blocks reporting (exit 2)
python -m compbench.human audit                    # 5% visual audit page
```
**Phase 4 — Weeks 6–8 → Gate 4 (κ reported)**
```bash
python -m compbench.human sample                   # ONCE, before anyone labels
python -m compbench.human pages                    # human/label_test.html for annotators A and B
python -m compbench.human adjudicate               # third person resolves disagreements
python -m compbench.human taxonomy                 # assign a cause to each verifier-vs-reference disagreement
python -m compbench.human analyse                  # κ per skill and model, confusion, FP/FF, ranking check, H5
```
**Phase 5 — Weeks 8–9 → Gate 5**
```bash
bash run_all.sh                                    # every table and figure from frozen artefacts
```

## What is computed where

| Proposal item | Output |
|---|---|
| Strict accuracy, upper bound, uncertain rate, pass@4, coverage, overall | `results/tables/test_headline.csv`, `test_results.md`, `test_headline.tex` |
| Paired Δ, bootstrap CI, Wilcoxon + Holm | `results/tables/test_paired.csv` |
| Difficulty cells (N, neutral/prior, typical/atypical, axis) | `results/tables/test_difficulty.csv` |
| H1–H4 calls | `results/tables/test_summary.json` → `hypotheses` |
| Mirror / shuffle / seed spread / COCO | `results/tables/controls_test.json`, `coco_check.json` |
| κ, p_o, prevalence, confusion, P/R/F1, false-pass / false-fail per model, Fisher test, HT-corrected ranking check, H5, taxonomy | `results/tables/human_validation.json` |
| Figs 3–7 | `results/figures/` |

## Splitting the GPU work (optional)

* `run_gpu_queue.sh` runs every remaining GPU stage in order and resumes after any stop.
* `kaggle/sdxl_seed1_kaggle.ipynb` generates SDXL seed 1 on Kaggle's 2x T4 (`generate --shard i/n --tag`);
  `kaggle/sd15_detect_kaggle.ipynb` computes SD-1.5 detection caches there (`detect --shard i/n --out`).
* `python -m compbench.merge_images --zip ...` and `python -m compbench.merge_detections --zip ...`
  merge the results (hash-checked, de-duplicated, provenance recorded). `kaggle/autopilot.sh`
  automates download and merge through the Kaggle CLI.
* With one reference annotator (`human/labels/test_A.csv` only), `human analyse` runs in
  single-annotator mode and reports inter-annotator agreement as unavailable.

## Implementation notes

* **Denominators** count every generated image. A missing object counts as a fail, and so
  does an image blocked by the SD-1.5 safety checker (blocked images are also counted
  separately).
* **κ** compares three classes: verifier *uncertain* ↔ human *cannot tell*. A binary κ
  (pass vs. not pass) is reported alongside it.
* The validation sample is stratified by verifier verdict. The model accuracies in the
  ranking check are therefore Horvitz–Thompson weighted (`ht_weight` in
  `human/validation_sample.csv`). The κ values describe the sample as drawn.
* All five models are pinned to Hugging Face commit hashes (diffusion models in
  `configs/generation.json`, detector models in `compbench/detect.py`). The generation log
  records the library versions for every image.
* Keep the Python environment outside OneDrive (e.g. `python -m venv %USERPROFILE%\venvs\compbench`),
  otherwise OneDrive tries to sync several GB of torch.
