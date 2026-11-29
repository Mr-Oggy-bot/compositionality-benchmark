# UCS532 P41: Compositionality Benchmark

**Shrey Singh (1024030973) and Manan Gangawal (1024030966)**
Public repository: https://github.com/Mr-Oggy-bot/compositionality-benchmark

Does an image satisfy the prompt's object counts, colour bindings and spatial relations,
and can the automatic grader be trusted? We compare pretrained SD-1.5 and SDXL using a
balanced, frozen benchmark and a GroundingDINO/SAM verifier. No diffusion model or detector
is trained by this project. This is an evaluation and reliability study.

## Main result

Strict accuracy counts uncertain verdicts as not passed. Intervals resample prompts, not
individual seeds. The committed table is `results/tables/test_headline.csv`.

| Model | Counting | Colour binding | Spatial relations | Overall |
|---|---:|---:|---:|---:|
| SD-1.5 | 0.215 | 0.080 | 0.070 | 0.122 |
| SDXL | 0.330 | 0.230 | 0.230 | 0.263 |
| SDXL minus SD-1.5 | +0.115 | +0.150 | +0.160 | |

All three paired comparisons favour SDXL after Holm correction. However, **counting is
not reliably measurable by this verifier**: its COCO check fails. The single AI reference
supports a robust colour ranking; corrected counting/spatial intervals contain zero.
These are not human-validated reliability results. Negative and incomplete gates are
reported in the report, not hidden.

## Dataset, subset and downloads

The project generates **300 test prompts** (100 counting, 100 colour binding, 100 spatial)
and **30 disjoint-vocabulary development prompts**. Tiny frozen prompt/annotation manifests
are retained as benchmark definitions and experimental evidence; image datasets and caches
are external downloads. The reported subset is:

- SD-1.5 test: 300 prompts x seeds **0, 1, 2, 3** = **1,200 images**.
- SDXL test: 300 prompts x seed **1** = **300 images**.
- Development: 30 prompts x 4 seeds x 2 models = **240 images**.
- Reference validation: **100 test images**, stratified by model, skill and verifier verdict.
- Real-image control: **60 COCO val2017 images**, 30 counting and 30 spatial; exact item IDs
  are in `data/coco_check/items.jsonl`. Original data: https://cocodataset.org/#download.

[Experiment data v1](https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/tag/data-v1)
contains the downloads below. Extra/partial runs in the image release are retained for
provenance and excluded from every reported test table. No Kaggle archive is included.

| Download | Contents |
|---|---|
| [images.zip](https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/images.zip) | 1.34 GiB; `data/images/` and `data/coco_check/`, including generation manifests |
| [detection-caches.zip](https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/detection-caches.zip) | 38 MiB; five cached detection files in `data/detections/` |
| [logs.zip](https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/logs.zip) | Original pipeline logs in `logs/` |
| [SHA256SUMS.txt](https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/SHA256SUMS.txt) | Archive SHA-256 checksums |

Exact sizes and hashes: [`data/RELEASE_MANIFEST.json`](data/RELEASE_MANIFEST.json).
Extract ZIPs at the repository root. No checkpoint download is needed for offline table replay.

## Requirements and one-command reproduction

Python 3.12 and Git Bash/Linux Bash are used for the CPU path:

```bash
python -m pip install -r requirements-cpu.txt
bash run_all.sh
```

`requirements.txt` lists the full CPU/GPU pipeline dependencies. `requirements-cpu.txt`
pins the versions used to validate offline replay. The default command works offline
from a fresh clone: it verifies the frozen prompt/configuration hashes and expected image
counts/seeds, rescoring the **committed per-image verdict logs**, regenerating the main table,
reference analysis, development ablation table and statistical figures. Committed control
results and failure-example images are retained. This mode is evidence replay, not a claim
that GPU inference has been rerun.

Outputs include `results/tables/test_headline.csv`, `test_headline.tex`, `test_summary.json`,
`human_validation.json`, `ablation.csv`, and a seed/version/runtime log at
`results/logs/reproduction.log`. The main table's numbers are recomputed, not copied.

For independent rule verification, download caches first (Git Bash/Linux):

```bash
curl --fail --location --output detection-caches.zip https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/detection-caches.zip
curl --fail --location --output SHA256SUMS.txt https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/SHA256SUMS.txt
# Compare its SHA-256 with the detection-caches.zip entry in SHA256SUMS.txt.
python -m zipfile -e detection-caches.zip .
bash run_all.sh --from-cache
```

The cache path reruns dev/test verification, COCO scoring, controls and the development
colour-reader grid. The config remains frozen. Existing figure examples remain available
without downloading all images. To restore the original images and logs as well:

```bash
curl --fail --location --output images.zip https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/images.zip
curl --fail --location --output logs.zip https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/logs.zip
sha256sum --check SHA256SUMS.txt
python -m zipfile -e images.zip .
python -m zipfile -e logs.zip .
```

Full regeneration needs `requirements.txt`, compatible CUDA PyTorch, checkpoint downloads
and GPU time. `bash run_all.sh --gpu` uses four test seeds for SD-1.5 and **seed 1 only** for
SDXL, matching the reported design. It does not automatically sample or relabel validation
images, and it never recalibrates the frozen test configuration. Checkpoint caches are
needed for an offline GPU demo; the CPU evidence-replay demo works without them.

## Hardware, runtime and seeds

Generation logs selected for the reported experiment are committed under
`results/logs/generation_{dev,test}_{sd15,sdxl}.jsonl`; they contain individual seeds,
checkpoint revisions, library versions, image SHA-256 and timings. Aggregates are in
`results/logs/generation_summary.json`.

| Stage | Hardware | Recorded generation time |
|---|---|---:|
| SD-1.5 test (1,200 images) | NVIDIA RTX 4060 Laptop GPU | 12,145.71 s (3.37 h) |
| SDXL test (300 images, seed 1) | Kaggle Tesla T4 hardware | 18,457.31 s (5.13 GPU-image h) |
| SD-1.5 development | RTX 4060 Laptop GPU | 1,581.98 s |
| SDXL development | RTX 4060 Laptop GPU, CPU offload | 30,191.22 s |

These are sums of per-image generation times, **not parallel wall-clock durations**;
model loading/detection is excluded. CPU replay took approximately 14 seconds in the
initial finalisation run on this laptop; use the committed reproduction log for the
measured run and environment. Different GPUs can produce different images despite seeds.
Generation uses 50 steps and fp16: SD-1.5 is 512 px, PNDM, guidance 7.5; SDXL is 1024 px,
Euler, guidance 5.0, no refiner. Bootstrap/random seeds are fixed in code and printed
by the reproduction command.

## Ablation, extension and proposal changes

The development-only colour-reader ablation uses the same 80 colour images/reference
labels: initial HSV kappa **0.611**, tuned HSV **0.639**, tuned CLIP **0.667**. It is a
descriptive dev comparison, not a claimed test gain. Evidence is committed in
`results/ablation_logs/`; `python -m compbench.ablate` reconstructs its table.

The extension investigates differential grader error. Reference-corrected SDXL-minus-SD1.5
gaps are counting **0.036 [-0.038, 0.073]**, colour **0.390 [0.184, 0.606]**, spatial
**0.193 [-0.139, 0.522]**. Only colour excludes zero. AI-reference agreement is
kappa **0.654 / 0.457 / 0.291** for counting/colour/spatial.

The proposal planned 2,400 test images and two independent human annotators. The actual
run reduces SDXL to one test seed and uses one AI annotator. Human adjudication and the
fully cause-labelled taxonomy remain incomplete. Gate 1 fails in full (counting dev
kappa 0.339, COCO match 0.750 < 0.800); Gate 2 is complete for the reduced design;
Gate 3 mirror/applicable shuffle controls pass; Gate 4 human validation is incomplete.
Offline replay supports Gate 5. H1 is supported by verifier scores, H2-H4 are inconclusive,
and H5 is not supported. None of the hypotheses was changed to fit the test result.

## Credits and reused assets

Our project code implements the benchmark templates, post-processing rules, calibration,
statistics and orchestration, with declared AI assistance. Pretrained inference and its
underlying implementations are reused; no model training is claimed.

| Asset | Source and use |
|---|---|
| SD-1.5 | [Stable Diffusion v1.5 checkpoint](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14` |
| SDXL | [Stability AI SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0), revision `462165984030d82259a11f4367a4eed129e94a7b` |
| GroundingDINO | [IDEA Research code](https://github.com/IDEA-Research/GroundingDINO), [HF checkpoint](https://huggingface.co/IDEA-Research/grounding-dino-base), revision `12bdfa3120f3e7ec7b434d90674b3396eccf88eb` |
| SAM | [Meta code](https://github.com/facebookresearch/segment-anything), [HF SAM ViT-B](https://huggingface.co/facebook/sam-vit-base), revision `70c1a07f894ebb5b307fd9eaaee97b9dfc16068f` |
| CLIP | [OpenAI code](https://github.com/openai/CLIP), [ViT-L/14 checkpoint](https://huggingface.co/openai/clip-vit-large-patch14), revision `32bd64288804d66eefd0ccbe215aa642df71cc41` |
| GenEval | [djghosh13/geneval](https://github.com/djghosh13/geneval), conceptual reference for object-focused grading and directional model comparison |
| COCO val2017 | [Dataset and original terms](https://cocodataset.org/#download), 60 real-image control examples identified in the item manifest |
| Model libraries | [Diffusers](https://github.com/huggingface/diffusers), [Transformers](https://github.com/huggingface/transformers), [PyTorch](https://github.com/pytorch/pytorch) |
| CPU/statistical libraries | NumPy, SciPy, scikit-learn, Pillow and Matplotlib; versions in the reproduction log |
| Report formatting | [Official CVPR author kit](https://github.com/cvpr-org/author-kit), `cvpr.sty` and `ieeenat_fullname.bst` reused with their embedded notices |

Related research papers and methods are cited in `report/refs.bib` and positioned in the
report. The prompt suite is project-generated; it is not a downloaded GenEval test set.

## Contribution statement and AI declaration

Responsibilities allocated for this submission, which **both authors must verify before
submission**: Shrey Singh handles data preparation and image-generation/experiment execution;
Manan Gangawal handles evaluation/reproducibility review and report/presentation review.
This allocation must be corrected if it differs from completed individual work.

**Claude supplied 240 development annotations and 100 test-reference annotations. They
are AI labels, not human ground truth.** ChatGPT/Codex assisted the finalisation with
reproducibility code, ablation scripts, report editing, slides and packaging. Historical
AI assistance beyond the available records has not been independently audited. The
reference-source limitation is carried into the report's conclusions. Both authors must
review the code, figures, citations and claims, confirm the declarations, and be able to
explain the work individually.

## Checks and remaining author actions

`python tests/test_core.py` runs CPU rule/statistic tests. A fresh clone on a separate
GitHub-hosted Ubuntu 24.04 runner reproduced the main, paired, difficulty and ablation
CSV tables exactly after ignoring platform line endings, and all 14 tests passed.
[Independent reproduction run](https://github.com/Mr-Oggy-bot/compositionality-benchmark/actions/runs/46248781996)
and its committed log at `results/logs/github_actions_reproduction.log` record the
environment, seeds and checks. This is a separate cloud machine; the team should also
rehearse the offline demo on the laptop used for the viva. Both authors must verify their
contributions and review the declaration on the report's final page before submission.
The report lists both authors' names and the date, 29 November 2026, as requested.
The updated course instruction requires two separate uploads: the original proposal PDF
and `UCS532_P41_1024030973_1024030966.zip`. Keep the proposal alongside the final ZIP
in the course submission; it is not included inside the ZIP.
