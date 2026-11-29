<div align="center">
  <h1>Compositionality Benchmark</h1>
  <p><strong>Does the image do what the prompt says?</strong></p>
  <p>Evaluating SD-1.5 and SDXL on object counts, colour binding and spatial relations</p>
  <p><strong>CS-UCS532 Open Challenge · Problem P41</strong><br>
  Shrey Singh (1024030973) · Manan Gangawal (1024030966)</p>
</div>

[![Fresh-clone reproduction](https://github.com/Mr-Oggy-bot/compositionality-benchmark/actions/workflows/reproduce.yml/badge.svg?branch=main)](https://github.com/Mr-Oggy-bot/compositionality-benchmark/actions/workflows/reproduce.yml)

[Quick start](#quick-start) · [Results](#results) · [Ablation](#ablation) · [Reliability](#reliability-and-failure-analysis) · [Data downloads](#data-and-downloads) · [Credits](#credits)

| Frozen test prompts | Reported test images | Compositional skills | Pretrained models |
|:---:|:---:|:---:|:---:|
| **300** | **1,500** | **3** | **2** |

An image can contain every requested object and still get the number, colours or positions
wrong. This project builds a balanced benchmark and checks both the generators and the
automatic grader used to score them. We implement prompt construction, verification rules,
calibration, statistics and error analysis around pretrained models; no model weights are trained.

> **Main finding:** SDXL receives higher strict verifier scores on all three skills.
> After correction using the single AI reference, **only the colour-binding advantage has
> a confidence interval that excludes zero**. Counting and spatial rankings need stronger validation.

## Quick start

**Python 3.12 · Linux Bash or Windows Git Bash · CPU replay**

```bash
git clone https://github.com/Mr-Oggy-bot/compositionality-benchmark.git
cd compositionality-benchmark
python -m pip install -r requirements-cpu.txt
bash run_all.sh
```

After dependencies are installed, the default command runs offline without image downloads
or a GPU. It verifies frozen prompt/configuration hashes and the expected image counts and
seeds, then recomputes results from **committed per-image verdict evidence**. It regenerates
the main, paired, difficulty, reference-validation and ablation results. Committed controls
and example images are retained; this mode does not repeat model inference.

| What to inspect | Output |
|---|---|
| Main accuracy table | [`test_headline.csv`](results/tables/test_headline.csv) · [`LaTeX table`](results/tables/test_headline.tex) |
| Paired comparisons and hypotheses | [`test_paired.csv`](results/tables/test_paired.csv) · [`test_results.md`](results/tables/test_results.md) |
| Reference agreement and corrected rankings | [`human_validation.json`](results/tables/human_validation.json) |
| Development ablation | [`ablation.csv`](results/tables/ablation.csv) |
| Versions, seeds and elapsed time | [`reproduction.log`](results/logs/reproduction.log) |

**Independent check:** a fresh GitHub clone on a separate Ubuntu 24.04 runner reproduced
all four checked CSV tables exactly after ignoring platform line endings, and **all 14 CPU
tests passed**. [View the run](https://github.com/Mr-Oggy-bot/compositionality-benchmark/actions/runs/46248781996)
or its [committed execution log](results/logs/github_actions_reproduction.log).

## Results

![Automatic verifier accuracy and model-ranking sensitivity after correction using one AI reference](docs/figures/benchmark_overview.png)

The left panel uses a full 0–100% accuracy scale. The right panel shows corrected
SDXL-minus-SD-1.5 gaps; the dashed line denotes no difference. Error bars are 95% bootstrap
confidence intervals. The corrected estimates use **100 AI-labelled reference images**.

| Model | Counting | Colour binding | Spatial relations | Overall |
|---|---:|---:|---:|---:|
| SD-1.5 | 0.215 | 0.080 | 0.070 | 0.122 |
| SDXL | **0.330** | **0.230** | **0.230** | **0.263** |
| SDXL minus SD-1.5 | +0.115 | +0.150 | +0.160 | — |

Strict accuracy counts uncertain verdicts as not passed. Each skill has 400 SD-1.5 images
and 100 SDXL images. Confidence intervals resample prompts rather than treating seeds as
independent prompts. Source: [`test_headline.csv`](results/tables/test_headline.csv).

| Paired comparison | SDXL − SD-1.5 | Holm-adjusted p | Automatic-verifier conclusion |
|---|---:|---:|---|
| Counting | +0.115 | 0.0143 | SDXL scores higher |
| Colour binding | +0.150 | 0.0011 | SDXL scores higher |
| Spatial relations | +0.160 | 0.0005 | SDXL scores higher |

Source: [`test_paired.csv`](results/tables/test_paired.csv). These conclusions concern the
**frozen automatic verifier**, whose reliability is examined below.

## How it works

```mermaid
flowchart LR
    P["Frozen balanced prompts"] --> G["SD-1.5 / SDXL images"]
    G --> D["GroundingDINO detection"]
    D --> V["Counting / colour / spatial rules"]
    C["240 development AI labels"] --> F["Calibrate and freeze"]
    F --> V
    V --> T["Pass / fail / uncertain"]
    T --> S["Scores and bootstrap CIs"]
    T --> R["Agreement and ranking sensitivity"]
    A["100 test AI-reference labels"] --> R
```

| Skill | Implemented check |
|---|---|
| Counting | Compare requested count with confident and borderline detections |
| Colour binding | Use SAM object masks and the selected CLIP masked-crop reader; check each object's requested colour |
| Spatial relations | Compare object-box geometry, with an uncertainty margin for borderline cases |

GroundingDINO is queried with object nouns, so requested colour words do not decide the
detection step. Calibration uses development images only; the test configuration is
frozen with hash **`cf742f1e40a9a1a1`**. Each verdict records a reason and configuration hash.
See [`configs/verifier.json`](configs/verifier.json), [`compbench/rules.py`](compbench/rules.py)
and [`report/main.tex`](report/main.tex) for the full method.

## Ablation

![Colour-reader ablation on 80 development images: initial HSV, tuned HSV and tuned CLIP](docs/figures/colour_reader_ablation.png)

| Colour reader | Split | Images | Agreement with AI reference, Cohen's κ |
|---|---|---:|---:|
| HSV, initial thresholds | Development | 80 | 0.611 |
| HSV, tuned | Development | 80 | 0.639 |
| CLIP, tuned | Development | 80 | **0.667** |

Tuned CLIP adds **0.029** agreement over tuned HSV using unrounded values. All arms use
the same development images and reference labels. This is descriptive development evidence;
it is not a claimed test-set gain or significance result. The frozen test configuration is unchanged.

Recreate the ablation table and README charts with:

```bash
python -m compbench.ablate
python scripts/build_readme_figures.py
```

Evidence: [`ablation.csv`](results/tables/ablation.csv) ·
[`per-image ablation logs`](results/ablation_logs/) ·
[`chart-generation script`](scripts/build_readme_figures.py).

## Reliability and failure analysis

The extension asks whether grader error changes the model ranking. The reference comes
from **one AI annotator**, not independent human judges. Corrected estimates use
Horvitz–Thompson weighting for the stratified validation sample.

| Skill | κ vs AI reference | Corrected gap, SDXL − SD-1.5 [95% CI] | Interval excludes zero? |
|---|---:|---:|---|
| Counting | 0.654 | +0.036 [−0.038, +0.073] | No |
| Colour binding | 0.457 | **+0.390 [+0.184, +0.606]** | **Yes** |
| Spatial relations | 0.291 | +0.193 [−0.139, +0.522] | No |

Source: [`human_validation.json`](results/tables/human_validation.json).
Counting also fails the real-image reliability gate: the 60-image COCO check matches
**0.750** of labels against the required **0.800**. It remains flagged as not reliably
measurable by this verifier, despite its higher agreement on generated reference images.

![Actual experiment examples showing colour swap, under-count or merged detection, and an uncertain counting verdict](results/figures/fig3_examples.png)

These are actual experiment images with detection boxes and recorded verdict reasons.
They show a generated colour swap, an under-count/merged-detection verdict and an uncertain
counting case. They help distinguish generation failures from grading problems; the examples
are diagnostics rather than human-certified ground truth.

<details>
<summary>View difficulty slices and additional diagnostic evidence</summary>

![Difficulty breakdown for counting, colour twins and colour failure types](results/figures/fig5_difficulty.png)

Counting generally worsens at larger requested counts, but SDXL's rebound at N=5 leaves
the monotonic-counting hypothesis inconclusive. Colour-prior conflicts and spatial ambiguity
expose further failure cases. The pre-declared hypothesis outcomes remain unchanged.

- [`Difficulty table`](results/tables/test_difficulty.csv)
- [`Mirror and shuffled-prompt controls`](results/tables/controls_test.json)
- [`COCO reliability check`](results/tables/coco_check.json)
- [`Test verdicts with reasons`](results/verdicts/)

</details>

## Changes from the proposal

| Item | Proposed | Completed |
|---|---|---|
| Test generation | 2,400 images; four seeds per model | 1,500 images; four SD-1.5 seeds and one SDXL seed |
| Reference validation | Two independent humans and adjudication | One AI reference; human double annotation incomplete |
| Disagreement taxonomy | Fully cause-labelled errors | Diagnostic analysis completed; formal cause labels incomplete |

| Gate | Recorded outcome | Evidence |
|---|---|---|
| 1 · Verifier reliability | Does not pass in full: counting dev κ 0.339; COCO 0.750 < 0.800 | [`calibration.json`](results/tables/calibration.json), [`coco_check.json`](results/tables/coco_check.json) |
| 2 · Image generation | Complete for the reduced design | [`generation_summary.json`](results/logs/generation_summary.json) |
| 3 · Controls | Mirror and applicable shuffle controls pass | [`controls_test.json`](results/tables/controls_test.json) |
| 4 · Human validation | Incomplete; single AI reference used | [`human_validation.json`](results/tables/human_validation.json) |
| 5 · Reproducibility | Offline replay passes on a separate cloud runner | [`execution log`](results/logs/github_actions_reproduction.log) |

**Hypotheses:** H1 is supported by verifier scores; H2–H4 are inconclusive; H5 is not
supported. The hypotheses were not rewritten to fit the results. The principal limits
are the reduced SDXL seed coverage, narrow prompt vocabulary, detector sensitivity and
absence of independent human validation.

## Data and downloads

The project generates **300 test prompts**: 100 counting, 100 colour binding and 100 spatial.
Development uses **30 prompts with a disjoint object vocabulary**. Small frozen prompt and
annotation manifests remain in Git as benchmark definitions and evidence. Bulk images,
detection caches and model checkpoints stay outside Git.

| Subset | Prompts / selection | Seeds | Images |
|---|---|---|---:|
| SD-1.5 test | 300 prompts | 0, 1, 2, 3 | 1,200 |
| SDXL test | Same 300 prompts | 1 | 300 |
| Development | 30 prompts × two models | 0, 1, 2, 3 | 240 |
| Test-reference validation | Stratified by model, skill and verifier verdict | From reported test subset | 100 |
| COCO real-image control | 30 counting + 30 spatial; val2017 | N/A | 60 |

COCO source: [official dataset downloads](https://cocodataset.org/#download).
Exact control IDs: [`data/coco_check/items.jsonl`](data/coco_check/items.jsonl).

[Experiment data v1](https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/tag/data-v1)
provides these downloads. Extra/partial image runs are retained for provenance and excluded
from all reported test tables. No Kaggle archive is included.

| Download | Size | Contents |
|---|---:|---|
| [Images](https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/images.zip) | 1.34 GiB | `data/images/` and `data/coco_check/`, including generation manifests |
| [Detection caches](https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/detection-caches.zip) | 38 MiB | Five cached detection files in `data/detections/` |
| [Original logs](https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/logs.zip) | 24 KB | Original pipeline logs in `logs/` |
| [SHA-256 checksums](https://github.com/Mr-Oggy-bot/compositionality-benchmark/releases/download/data-v1/SHA256SUMS.txt) | Small text file | Archive integrity checks |

Exact sizes and hashes: [`data/RELEASE_MANIFEST.json`](data/RELEASE_MANIFEST.json).
Extract archives at the repository root. No checkpoint download is needed for CPU evidence replay.

## Reproducibility

| Mode | Command | Required inputs | What it does |
|---|---|---|---|
| CPU evidence replay | `bash run_all.sh` | Committed evidence + CPU requirements | Recomputes tables, reference analysis, ablation and statistical figures |
| Cached rule verification | `bash run_all.sh --from-cache` | Detection-cache download | Reruns verification, COCO scoring, controls and development ablation |
| GPU regeneration | `bash run_all.sh --gpu` | Full requirements, CUDA, pretrained checkpoints | Regenerates images and detections for the reported seed design, then runs analysis |

[`requirements-cpu.txt`](requirements-cpu.txt) pins the validated CPU environment.
[`requirements.txt`](requirements.txt) lists full CPU/GPU dependencies. All modes keep
the test configuration frozen. The GPU path uses four SD-1.5 test seeds and **SDXL seed 1
only**; reference images are not automatically sampled or relabelled.

<details>
<summary>Download caches, verify checksums and run optional modes</summary>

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

</details>

## Hardware and runtime

| Stage | Hardware | Recorded generation time |
|---|---|---:|
| SD-1.5 test (1,200 images) | NVIDIA RTX 4060 Laptop GPU | 12,145.71 s (3.37 h) |
| SDXL test (300 images, seed 1) | Kaggle Tesla T4 hardware | 18,457.31 s (5.13 GPU-image h) |
| SD-1.5 development | RTX 4060 Laptop GPU | 1,581.98 s |
| SDXL development | RTX 4060 Laptop GPU, CPU offload | 30,191.22 s |

These are sums of per-image generation times, not parallel wall-clock durations; model
loading and detection are excluded. Generation uses 50 steps and fp16: SD-1.5 at 512 px,
PNDM, guidance 7.5; SDXL at 1024 px, Euler, guidance 5.0, refiner off.

The independent Ubuntu runner completed CPU replay in **5.716 seconds**, excluding
dependency installation. This is a measured run rather than a hardware-independent runtime
guarantee. Generation and statistical seeds are fixed and printed in logs; GPUs may still
produce different images despite identical seeds.

Evidence: [`generation logs`](results/logs/) ·
[`generation summary`](results/logs/generation_summary.json) ·
[`independent replay log`](results/logs/github_actions_reproduction.log).

## Repository guide

```text
compbench/             Generation, verification, calibration and statistical analysis
configs/               Generation settings and frozen verifier configuration
data/prompts/          Frozen prompt suite, split lock and shuffle map
human/                 Annotation guidelines, sample and declared AI reference labels
results/verdicts/      Per-image verdicts, reasons and configuration hashes
results/ablation_logs/ Per-image development ablation evidence
results/tables/        Main table, paired tests, controls and reliability analysis
results/logs/          Seeds, generation timings and reproduction evidence
results/figures/       Report figures and diagnostic examples
docs/figures/          README charts generated from committed results
scripts/               README chart-generation script
report/                CVPR LaTeX source and references
tests/                 CPU rules and statistics checks
run_all.sh             One-command reproduction entry point
```

## Credits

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

## Team and AI declaration

**Assigned submission responsibilities — both authors must verify these against their
completed work before submission:**

| Team member | Roll number | Assigned responsibility |
|---|---|---|
| Shrey Singh | 1024030973 | Data preparation and image-generation/experiment execution |
| Manan Gangawal | 1024030966 | Evaluation/reproducibility review; report and presentation review |

Correct this allocation if it differs from actual individual contributions.

**Claude supplied 240 development annotations and 100 test-reference annotations. These
are AI labels, not human ground truth.** ChatGPT/Codex assisted reproducibility code,
ablation scripts, analysis, report editing, slides, README visuals and packaging.
Historical AI assistance beyond the available records has not been independently audited.
Both authors remain responsible for reviewing the code, figures, citations and claims,
confirming the declarations, and explaining the work individually.

## Submission

The updated course instruction requires **two separate uploads**:

| Local hand-in file | Purpose |
|---|---|
| Original proposal PDF | Retain or re-upload the proposal alongside the final ZIP |
| `UCS532_P41_1024030973_1024030966.zip` | Final report PDF, one 10-slide PPTX, repository link and results/logs |

The proposal is separate from the ZIP. Hand-in binaries, bulk data and checkpoints are
kept outside the source repository. The submission report contains the author-supplied
signature images, both names and the date, 29 November 2026. The signature images are private
and excluded from Git. Before submission, verify actual contributions and rehearse the offline
demo on the laptop used for the viva.
