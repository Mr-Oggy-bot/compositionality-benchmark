"""P41 — A Compositionality Benchmark for Text-to-Image Models.

Pipeline stages (each reads the previous stage's versioned file):

    prompts   -> data/prompts/{test,dev}.jsonl  (+ prompts.lock.json, SHA-256 frozen)
    generate  -> data/images/<split>/<model>/*.png (+ generation_log.jsonl)      [GPU]
    detect    -> data/detections/<split>_<model>.jsonl  (raw GroundingDINO boxes,
                 SAM-mask colour histograms, optional CLIP colour probs)          [GPU]
    verify    -> results/verdicts/<split>_<model>.jsonl  (pure rules, CPU, fast)
    score     -> results/tables/*
    controls  -> results/tables/controls_*
    human     -> human/*  (sampling, annotation pages, kappa, differential error)
    figures   -> results/figures/*
"""

__version__ = "1.0.0"

# Tables and logs use non-ASCII symbols (Δ, κ, τ, ≥). On Windows the console default is
# cp1252, which cannot encode them, so force UTF-8 output for every compbench entry point.
import os as _os
import sys as _sys

# The Hugging Face Xet transfer backend can stall at 0 bytes on some networks; plain HTTP
# downloads are reliable. Set before huggingface_hub is imported by any stage.
_os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

for _stream in (_sys.stdout, _sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
