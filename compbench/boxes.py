"""Box geometry and duplicate suppression (Section 5.3, Detection). Pure numpy.

Boxes are [x0, y0, x1, y1] in pixels.
"""
from __future__ import annotations

import numpy as np


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def iou(a, b) -> float:
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def inside_fraction(inner, outer) -> float:
    """Share of `inner`'s area that lies inside `outer`."""
    a = area(inner)
    return intersection(inner, outer) / a if a > 0 else 0.0


def nms(dets: list[dict], iou_thr: float) -> list[dict]:
    dets = sorted(dets, key=lambda d: -d["score"])
    keep: list[dict] = []
    for d in dets:
        if all(iou(d["box"], k["box"]) <= iou_thr for k in keep):
            keep.append(d)
    return keep


def group_box_suppression(dets: list[dict], min_children: int, containment: float) -> list[dict]:
    """Drop a box that contains >= min_children other same-class boxes
    (GroundingDINO often adds one box around a whole group of instances)."""
    out = []
    for i, d in enumerate(dets):
        children = sum(
            1 for j, e in enumerate(dets)
            if j != i and area(e["box"]) < area(d["box"]) and inside_fraction(e["box"], d["box"]) >= containment
        )
        if children < min_children:
            out.append(d)
    return out


def part_suppression(dets: list[dict], containment: float) -> list[dict]:
    """Drop a box that lies >= containment inside a higher-scoring box (an object part)."""
    dets = sorted(dets, key=lambda d: -d["score"])
    keep: list[dict] = []
    for d in dets:
        if all(inside_fraction(d["box"], k["box"]) < containment for k in keep):
            keep.append(d)
    return keep


def clean_detections(raw: list[dict], tau_low: float, det_cfg: dict) -> list[dict]:
    """Score floor -> NMS -> group-box suppression -> part suppression. Returns sorted by score."""
    dets = [dict(d, raw_index=i) for i, d in enumerate(raw) if d["score"] >= tau_low]
    dets = nms(dets, det_cfg["nms_iou"])
    dets = group_box_suppression(dets, det_cfg["group_box_min_children"], det_cfg["containment"])
    dets = part_suppression(dets, det_cfg["containment"])
    return sorted(dets, key=lambda d: -d["score"])


def normalise(box, width: int, height: int) -> tuple[float, float, float, float]:
    """-> (cx, cy, w, h) in [0,1] image coordinates, origin top-left, y downward."""
    x0, y0, x1, y1 = box
    return ((x0 + x1) / 2 / width, (y0 + y1) / 2 / height, (x1 - x0) / width, (y1 - y0) / height)


def as_array(dets: list[dict]) -> np.ndarray:
    return np.array([d["box"] for d in dets], dtype=float).reshape(-1, 4)
