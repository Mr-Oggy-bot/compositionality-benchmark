"""Colour reading inside an object mask (Section 5.3, Colour binding). numpy + scipy only.

The detection stage stores a sparse 3-D HSV histogram of each mask, so every HSV
threshold in configs/verifier.json can be recalibrated later without re-running SAM.
Bin widths: hue 5 degrees (72 bins), saturation 0.05 (20 bins), value 0.05 (20 bins).
"""
from __future__ import annotations

import numpy as np

H_BINS, S_BINS, V_BINS = 72, 20, 20
H_STEP, S_STEP, V_STEP = 360 / H_BINS, 1 / S_BINS, 1 / V_BINS


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """uint8/float RGB (...,3) -> HSV with H in [0,360), S,V in [0,1]."""
    rgb = rgb.astype(np.float64)
    if rgb.max() > 1.0:
        rgb = rgb / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(-1)
    mn = rgb.min(-1)
    d = mx - mn
    h = np.zeros_like(mx)
    nz = d > 1e-12
    rm = nz & (mx == r)
    gm = nz & (mx == g) & ~rm
    bm = nz & ~rm & ~gm
    h[rm] = (60 * ((g[rm] - b[rm]) / d[rm])) % 360
    h[gm] = 60 * ((b[gm] - r[gm]) / d[gm]) + 120
    h[bm] = 60 * ((r[bm] - g[bm]) / d[bm]) + 240
    s = np.where(mx > 1e-12, d / np.maximum(mx, 1e-12), 0.0)
    return np.stack([h % 360, s, mx], -1)


def erode(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask.astype(bool)
    from scipy.ndimage import binary_erosion
    return binary_erosion(mask.astype(bool), iterations=px)


def central_box_mask(shape: tuple[int, int], box, frac: float = 0.5) -> np.ndarray:
    """Fallback region: the central `frac` x `frac` part of the box."""
    h, w = shape
    x0, y0, x1, y1 = box
    cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * frac, (y1 - y0) * frac
    m = np.zeros((h, w), bool)
    xa, xb = int(max(0, round(cx - bw / 2))), int(min(w, round(cx + bw / 2)))
    ya, yb = int(max(0, round(cy - bh / 2))), int(min(h, round(cy + bh / 2)))
    m[ya:yb, xa:xb] = True
    return m


def hsv_histogram(rgb: np.ndarray, mask: np.ndarray) -> list[list[int]]:
    """Sparse histogram [[flat_bin, count], ...] of pixels under `mask`."""
    px = rgb[mask.astype(bool)]
    if px.size == 0:
        return []
    hsv = rgb_to_hsv(px)
    hi = np.minimum((hsv[:, 0] / H_STEP).astype(int), H_BINS - 1)
    si = np.minimum((hsv[:, 1] / S_STEP).astype(int), S_BINS - 1)
    vi = np.minimum((hsv[:, 2] / V_STEP).astype(int), V_BINS - 1)
    flat = (hi * S_BINS + si) * V_BINS + vi
    idx, cnt = np.unique(flat, return_counts=True)
    return [[int(i), int(c)] for i, c in zip(idx, cnt)]


def _label_table(cfg: dict) -> np.ndarray:
    """Label every (h,s,v) bin: -1 = excluded shadow, else index into colours list."""
    colours = colour_names(cfg)
    lab = np.full((H_BINS, S_BINS, V_BINS), -1, int)
    h_lo = np.arange(H_BINS) * H_STEP
    s_lo = np.arange(S_BINS) * S_STEP
    v_lo = np.arange(V_BINS) * V_STEP
    hue_label = np.full(H_BINS, -1, int)
    for name, a, b in cfg["hue_bins"]:
        sel = (h_lo + 1e-9 >= a) & (h_lo + 1e-9 < b)
        hue_label[sel] = colours.index(name)
    eps = 1e-9
    for si, s in enumerate(s_lo):
        for vi, v in enumerate(v_lo):
            if v + eps < cfg["shadow_v"]:
                continue  # shadow: excluded
            if s + eps < cfg["achromatic_s"]:
                lab[:, si, vi] = colours.index("white" if v + eps >= cfg["white_v"] else "black")
            else:
                lab[:, si, vi] = hue_label
    return lab


_TABLE_CACHE: dict[str, np.ndarray] = {}


def colour_names(cfg: dict) -> list[str]:
    names: list[str] = []
    for name, _, _ in cfg["hue_bins"]:
        if name not in names:
            names.append(name)
    return names + ["white", "black"]


def shares_from_histogram(hist: list[list[int]], cfg: dict) -> tuple[dict[str, float], int]:
    """-> ({colour: share among non-shadow pixels}, number of counted pixels)."""
    key = repr((cfg["hue_bins"], cfg["shadow_v"], cfg["achromatic_s"], cfg["white_v"]))
    if key not in _TABLE_CACHE:
        _TABLE_CACHE[key] = _label_table(cfg).reshape(-1)
    table = _TABLE_CACHE[key]
    names = colour_names(cfg)
    counts = np.zeros(len(names))
    for idx, c in hist:
        lab = table[idx]
        if lab >= 0:
            counts[lab] += c
    total = int(counts.sum())
    if total == 0:
        return {n: 0.0 for n in names}, 0
    return {n: float(counts[i] / total) for i, n in enumerate(names)}, total


def judge_object_colour(shares: dict[str, float], required: str, pass_share: float,
                        fail_share: float) -> tuple[str, str]:
    """-> (verdict, dominant colour). pass: share(req) >= pass_share and largest;
    fail: share(req) < fail_share; otherwise uncertain."""
    dominant = max(shares, key=shares.get)
    s = shares.get(required, 0.0)
    if s >= pass_share and shares[dominant] <= s + 1e-12:
        return "pass", dominant
    if s < fail_share:
        return "fail", dominant
    return "uncertain", dominant
