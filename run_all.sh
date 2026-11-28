#!/usr/bin/env bash
# Reproduce the main table offline from committed, per-image verdict logs.
# --from-cache also reruns verification and the development ablation from downloaded caches.
# --gpu regenerates the reported image design and then runs the cache pipeline.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
"$PY" -m compbench.reproduce "$@"
