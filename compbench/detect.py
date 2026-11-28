"""Detection cache (GPU). Runs GroundingDINO with noun-only queries, and for colour prompts
SAM box-prompted masks (eroded 2 px) -> sparse HSV histograms, plus optional CLIP colour
probabilities on the masked crop. Rules are applied later by `verify.py` on CPU, so every
threshold can be recalibrated without touching the GPU again.

    python -m compbench.detect --split test --model sd15 [--with-shuffle] [--clip]
"""
from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import numpy as np

from .colour import central_box_mask, erode, hsv_histogram
from .common import (DETECTIONS_DIR, IMAGES_DIR, PROMPTS_DIR, append_jsonl, image_id, iter_jsonl,
                     load_json, load_prompts)
from .vocab import COLOURS

GDINO_ID = "IDEA-Research/grounding-dino-base"
SAM_ID = "facebook/sam-vit-base"
CLIP_ID = "openai/clip-vit-large-patch14"
# Hub commits pinned 2026-11-28 so detection is reproducible.
REVISIONS = {GDINO_ID: "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
             SAM_ID: "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f",
             CLIP_ID: "32bd64288804d66eefd0ccbe215aa642df71cc41"}
SCORE_FLOOR = 0.15      # lowest tau_low the calibration grid may choose
TOP_K_COLOUR = 3        # colour data cached for the top-k boxes per noun
ERODE_PX = 2


class Detector:
    def __init__(self, device: str = "cuda", use_sam: bool = True, use_clip: bool = False):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch = torch
        self.device = device
        self.proc = AutoProcessor.from_pretrained(GDINO_ID, revision=REVISIONS[GDINO_ID])
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID, revision=REVISIONS[GDINO_ID]).to(device).eval()
        sig = inspect.signature(self.proc.post_process_grounded_object_detection).parameters
        self._thr_kw = "threshold" if "threshold" in sig else "box_threshold"
        self.sam = self.sam_proc = None
        if use_sam:
            from transformers import SamModel, SamProcessor
            self.sam_proc = SamProcessor.from_pretrained(SAM_ID, revision=REVISIONS[SAM_ID])
            self.sam = SamModel.from_pretrained(SAM_ID, revision=REVISIONS[SAM_ID]).to(device).eval()
        self.clip = self.clip_proc = None
        if use_clip:
            from transformers import CLIPModel, CLIPProcessor
            self.clip_proc = CLIPProcessor.from_pretrained(CLIP_ID, revision=REVISIONS[CLIP_ID])
            self.clip = CLIPModel.from_pretrained(CLIP_ID, revision=REVISIONS[CLIP_ID]).to(device).eval()

    # ------------------------------------------------------------ GroundingDINO
    def boxes(self, image, noun: str) -> list[dict]:
        text = f"a {noun}."   # noun only, never the attribute
        inputs = self.proc(images=image, text=text, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        kw = {self._thr_kw: SCORE_FLOOR, "text_threshold": SCORE_FLOOR,
              "target_sizes": [image.size[::-1]]}
        res = self.proc.post_process_grounded_object_detection(outputs, inputs["input_ids"], **kw)[0]
        out = []
        for box, score in zip(res["boxes"].cpu().numpy().tolist(), res["scores"].cpu().numpy().tolist()):
            w, h = image.size
            box = [max(0.0, box[0]), max(0.0, box[1]), min(float(w), box[2]), min(float(h), box[3])]
            out.append({"box": [round(v, 2) for v in box], "score": round(float(score), 4)})
        return sorted(out, key=lambda d: -d["score"])

    # ------------------------------------------------------------ SAM
    def sam_embedding(self, image):
        inputs = self.sam_proc(image, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            emb = self.sam.get_image_embeddings(inputs["pixel_values"])
        return emb, inputs

    def sam_mask(self, image, emb_inputs, box) -> np.ndarray:
        emb, base = emb_inputs
        inputs = self.sam_proc(image, input_boxes=[[box]], return_tensors="pt").to(self.device)
        inputs.pop("pixel_values", None)
        with self.torch.no_grad():
            out = self.sam(image_embeddings=emb, multimask_output=False, **inputs)
        masks = self.sam_proc.image_processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())
        return masks[0][0, 0].numpy().astype(bool)

    # ------------------------------------------------------------ CLIP colour reader
    def clip_colours(self, rgb: np.ndarray, mask: np.ndarray, box, noun: str) -> dict:
        from PIL import Image
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        crop = rgb.copy()
        crop[~mask] = 128                       # neutral background outside the mask
        crop = crop[max(0, y0):y1, max(0, x0):x1]
        if crop.size == 0:
            return {}
        texts = [f"a photo of a {c} {noun}" for c in COLOURS]
        inputs = self.clip_proc(text=texts, images=Image.fromarray(crop), return_tensors="pt",
                                padding=True).to(self.device)
        with self.torch.no_grad():
            probs = self.clip(**inputs).logits_per_image.softmax(-1)[0].cpu().numpy()
        return {c: round(float(p), 4) for c, p in zip(COLOURS, probs)}

    # ------------------------------------------------------------ one image
    def run(self, image, nouns: list[str], colour_nouns: set[str]) -> dict:
        rgb = np.asarray(image.convert("RGB"))
        out: dict = {}
        emb = None
        for noun in nouns:
            dets = self.boxes(image, noun)
            entry = {"dets": dets, "colour": []}
            if noun in colour_nouns and self.sam is not None:
                emb = emb or self.sam_embedding(image)
                for i, d in enumerate(dets[:TOP_K_COLOUR]):
                    mask = self.sam_mask(image, emb, d["box"])
                    x0, y0, x1, y1 = d["box"]
                    box_area = max(1.0, (x1 - x0) * (y1 - y0))
                    # restrict the mask to its box (SAM can leak) before eroding
                    boxm = np.zeros_like(mask)
                    boxm[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))] = True
                    mask = erode(mask & boxm, ERODE_PX)
                    entry["colour"].append({
                        "raw_index": i,
                        "mask_frac": round(float(mask.sum()) / box_area, 4),
                        "hist_mask": hsv_histogram(rgb, mask),
                        "hist_center": hsv_histogram(rgb, central_box_mask(mask.shape, d["box"])),
                        "clip": self.clip_colours(rgb, mask, d["box"], noun) if self.clip else None,
                    })
            out[noun] = entry
        return out


def nouns_for(prompt: dict) -> list[str]:
    return [o["name"] for o in prompt["objects"]]


def run_split(split: str, model: str, with_shuffle: bool, use_clip: bool, image_root: Path | None = None,
              tag: str = "", device: str = "cuda", shard: str | None = None,
              out: Path | None = None) -> Path:
    from PIL import Image
    prompts = load_prompts(split)
    by_id = {p["prompt_id"]: p for p in prompts}
    smap = load_json(PROMPTS_DIR / "shuffle_map.json")[split] if with_shuffle else {}
    folder = model + (f"_{tag}" if tag else "")
    img_dir = (image_root or IMAGES_DIR / split) / folder
    log = {r["image_id"]: r for r in iter_jsonl(img_dir / "generation_log.jsonl")}
    out_path = out or DETECTIONS_DIR / f"{split}_{folder}.jsonl"
    done = {r["image_id"] for r in iter_jsonl(out_path)}
    det = Detector(device=device, use_clip=use_clip)
    todo = [(p, iid) for p in prompts for iid in
            sorted(i for i in log if log[i]["prompt_id"] == p["prompt_id"]) if iid not in done]
    if shard:
        si, sn = (int(x) for x in shard.split("/"))
        todo = [t for k, t in enumerate(todo) if k % sn == si]
    print(f"detect {split}/{folder}: {len(todo)} images")
    for k, (p, iid) in enumerate(todo, 1):
        img = Image.open(img_dir / f"{iid}.png").convert("RGB")
        nouns = nouns_for(p)
        colour_nouns = set(nouns) if p["skill"] == "colour" else set()
        if with_shuffle:
            q = by_id[smap[p["prompt_id"]]]
            nouns += [n for n in nouns_for(q) if n not in nouns]
            if q["skill"] == "colour":
                colour_nouns |= set(nouns_for(q))
        rec = {"image_id": iid, "prompt_id": p["prompt_id"], "model": model, "seed": log[iid]["seed"],
               "split": split, "width": img.size[0], "height": img.size[1],
               "blocked": log[iid].get("blocked", False),
               "nouns": det.run(img, nouns, colour_nouns)}
        append_jsonl(out_path, rec)
        if k % 25 == 0 or k == len(todo):
            print(f"  {k}/{len(todo)}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--with-shuffle", action="store_true", help="also cache nouns of the shuffle-control prompt")
    ap.add_argument("--clip", action="store_true", help="also cache CLIP colour probabilities (second arm)")
    ap.add_argument("--device", default="cuda", help="cuda or cpu")
    ap.add_argument("--shard", default=None, help="i/n: every n-th pending image (parallel GPUs)")
    ap.add_argument("--out", type=Path, default=None, help="output jsonl (default data/detections/<split>_<model>.jsonl)")
    args = ap.parse_args()
    run_split(args.split, args.model, args.with_shuffle, args.clip, tag=args.tag, device=args.device,
              shard=args.shard, out=args.out)


if __name__ == "__main__":
    main()
