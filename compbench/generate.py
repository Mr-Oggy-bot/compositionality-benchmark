"""Generate images (Section 7, Generation settings). Resumable: an image is skipped when its
PNG exists *and* has a log line with a matching SHA-256.

    python -m compbench.generate --model sd15 --split test
    python -m compbench.generate --model sdxl --split test --seeds 0 1      # fallback plan
    python -m compbench.generate --model sdxl --split dev --guidance 7.5 --tag g75

Settings: native resolution, library-default scheduler, 50 steps, model-default guidance
(7.5 / 5.0), no negative prompt, fp16, SDXL refiner off, seeds {0,1,2,3}.
"""
from __future__ import annotations

import argparse
import platform
import time

from .common import CONFIGS, IMAGES_DIR, iter_jsonl, append_jsonl, image_id, load_json, load_prompts, sha256_file


def _versions() -> dict:
    import diffusers
    import torch
    import transformers
    return {"torch": torch.__version__, "diffusers": diffusers.__version__,
            "transformers": transformers.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "python": platform.python_version()}


def load_pipeline(model: str, cfg: dict, low_vram: bool):
    import torch
    import diffusers
    m = cfg["models"][model]
    cls = getattr(diffusers, m["pipeline"])
    dtype = torch.float16 if cfg["dtype"] == "float16" else torch.float32
    kwargs = dict(torch_dtype=dtype, revision=m["revision"], use_safetensors=True)
    try:
        pipe = cls.from_pretrained(m["repo"], variant="fp16", **kwargs)
    except Exception:  # some revisions have no fp16 variant files
        pipe = cls.from_pretrained(m["repo"], **kwargs)
    if model == "sd15" and not m.get("safety_checker", True):
        pipe.safety_checker = None
    pipe.set_progress_bar_config(disable=True)
    if low_vram:
        pipe.enable_model_cpu_offload()
        # diffusers >= 0.40 moved VAE slicing/tiling from the pipeline onto the VAE itself.
        for new, old in (("enable_slicing", "enable_vae_slicing"), ("enable_tiling", "enable_vae_tiling")):
            if hasattr(pipe.vae, new):
                getattr(pipe.vae, new)()
            elif hasattr(pipe, old):
                getattr(pipe, old)()
    else:
        pipe = pipe.to("cuda")
        pipe.enable_attention_slicing()
    resolved = getattr(pipe, "_internal_dict", {}).get("_name_or_path", m["repo"])
    return pipe, resolved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["sd15", "sdxl"])
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--guidance", type=float, default=None, help="override (dev-only fixed-guidance check)")
    ap.add_argument("--tag", default="", help="suffix for the output folder, e.g. g75")
    ap.add_argument("--low-vram", action="store_true",
                    help="CPU offload + VAE tiling (recommended for SDXL on 8 GB GPUs)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts (smoke test)")
    ap.add_argument("--shard", default=None, help="i/n: only prompts whose index %% n == i (parallel GPUs)")
    ap.add_argument("--range", dest="prange", default=None, help="a:b: only prompts with index a <= i < b")
    args = ap.parse_args()

    import torch
    if args.guidance is not None and args.split != "dev":
        raise SystemExit("Guidance overrides are allowed on dev prompts only (proposal Section 7).")
    cfg = load_json(CONFIGS / "generation.json")
    m = cfg["models"][args.model]
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    guidance = args.guidance if args.guidance is not None else m["guidance"]
    prompts = load_prompts(args.split)
    if args.limit:
        prompts = prompts[: args.limit]
    if args.prange:
        a, b = (int(x) for x in args.prange.split(":"))
        prompts = prompts[a:b]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        prompts = [p for k, p in enumerate(prompts) if k % n == i]

    folder = args.model + (f"_{args.tag}" if args.tag else "")
    out_dir = IMAGES_DIR / args.split / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "generation_log.jsonl"
    done = {r["image_id"]: r for r in iter_jsonl(log_path)}

    todo = []
    for p in prompts:
        for s in seeds:
            iid = image_id(p["prompt_id"], s)
            png = out_dir / f"{iid}.png"
            if iid in done and png.exists() and sha256_file(png) == done[iid]["sha256"]:
                continue
            todo.append((p, s))
    print(f"{args.model}/{args.split}: {len(todo)} images to generate ({len(prompts) * len(seeds)} planned)")
    if not todo:
        return

    pipe, resolved = load_pipeline(args.model, cfg, args.low_vram)
    versions = _versions()
    res = m["resolution"]
    for k, (p, s) in enumerate(todo, 1):
        iid = image_id(p["prompt_id"], s)
        gen = torch.Generator(device="cpu" if args.low_vram else "cuda").manual_seed(s)
        t0 = time.time()
        out = pipe(prompt=p["prompt"], negative_prompt=cfg["negative_prompt"], height=res, width=res,
                   num_inference_steps=cfg["steps"], guidance_scale=guidance, generator=gen)
        img = out.images[0]
        blocked = bool(getattr(out, "nsfw_content_detected", None) and out.nsfw_content_detected[0])
        png = out_dir / f"{iid}.png"
        img.save(png)
        append_jsonl(log_path, {
            "image_id": iid, "prompt_id": p["prompt_id"], "prompt": p["prompt"], "seed": s,
            "model": args.model, "repo": m["repo"], "revision": m["revision"], "resolved": resolved,
            "resolution": res, "steps": cfg["steps"], "guidance": guidance,
            "scheduler": type(pipe.scheduler).__name__, "dtype": cfg["dtype"],
            "blocked": blocked, "sha256": sha256_file(png), "seconds": round(time.time() - t0, 2),
            "generator_device": "cpu" if args.low_vram else "cuda", "versions": versions,
        })
        if k % 10 == 0 or k == len(todo):
            print(f"  {k}/{len(todo)}  last {time.time() - t0:.1f}s  blocked={blocked}")


if __name__ == "__main__":
    main()
