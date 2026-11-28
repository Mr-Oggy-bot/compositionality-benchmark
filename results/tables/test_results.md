# Results — split `test`

## Strict accuracy (prompt-clustered 95% CI)

| Model | Skill | Strict acc. | Upper bound | Uncertain | pass@4 | Coverage | per-seed |
|---|---|---|---|---|---|---|---|
| sd15 | counting | 0.215 [0.163, 0.268] | 0.367 | 0.152 | 0.460 | 1.000 | 0.16, 0.17, 0.34, 0.19 |
| sd15 | colour | 0.080 [0.052, 0.107] | 0.195 | 0.115 | 0.270 | 0.615 | 0.07, 0.09, 0.08, 0.08 |
| sd15 | spatial | 0.070 [0.040, 0.105] | 0.305 | 0.235 | 0.200 | 0.383 | 0.07, 0.09, 0.05, 0.07 |
| sd15 | **overall** | 0.122 | | | | | |
| sdxl | counting | 0.330 [0.240, 0.420] | 0.440 | 0.110 | 0.330 | 1.000 | 0.33 |
| sdxl | colour | 0.230 [0.150, 0.310] | 0.450 | 0.220 | 0.230 | 0.960 | 0.23 |
| sdxl | spatial | 0.230 [0.150, 0.320] | 0.580 | 0.350 | 0.230 | 0.760 | 0.23 |
| sdxl | **overall** | 0.263 | | | | | |

## Paired comparison  Δ = SDXL − SD-1.5

| Skill | Δ [95% CI] | Wilcoxon p | Holm p | Call |
|---|---|---|---|---|
| counting | 0.115 [0.022, 0.210] | 0.0143 | 0.0143 | SDXL better |
| colour | 0.150 [0.070, 0.233] | 0.0005 | 0.0011 | SDXL better |
| spatial | 0.160 [0.085, 0.240] | 0.0002 | 0.0005 | SDXL better |

## Pre-declared hypotheses

- **H1** SDXL > SD-1.5 on colour binding and spatial relations: **supported**
- **H2** SDXL's counting gain is smaller than its gain on either other skill: **inconclusive**
- **H3** Counting accuracy is non-increasing in N for both models: **inconclusive**
- **H4** Atypical-colour twins score below typical twins within prior-conflict pairs: **inconclusive**
- **H5** Verifier kappa >= 0.60 on every skill, colour binding lowest: **pending human validation (python -m compbench.human analyse)**
