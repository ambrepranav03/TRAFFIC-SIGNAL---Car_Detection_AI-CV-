"""Duplicate suppression, ID assignment and car counting."""
from typing import Dict, List, Sequence

import numpy as np

from config import settings as cfg
from core.types import Detection


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def non_max_suppression(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> List[int]:
    """Plain greedy NMS. Returns indices of boxes to keep."""
    order = list(np.argsort(-np.asarray(scores)))
    keep: List[int] = []
    for i in order:
        if all(iou(boxes[i], boxes[k]) < iou_thr for k in keep):
            keep.append(int(i))
    return keep


def suppress_duplicates(dets: List[Detection]) -> List[Detection]:
    """Second duplicate-removal pass after the model's own NMS.

    * Same class: boxes overlapping more than DUP_IOU_SAME_CLASS keep only the most confident.
    * Different *vehicle* classes: an almost identical box (car + truck) is the same object -> keep one.
    * People are never suppressed by vehicles (a rider overlaps a motorcycle legitimately).
    """
    kept: List[Detection] = []
    for d in sorted(dets, key=lambda x: -x.confidence):
        dup = False
        for k in kept:
            ov = iou(d.box, k.box)
            if d.object_type == k.object_type and ov >= cfg.DUP_IOU_SAME_CLASS:
                dup = True
            elif d.object_type != "person" and k.object_type != "person" and ov >= cfg.DUP_IOU_CROSS_VEHICLE:
                dup = True
            if dup:
                break
        if not dup:
            kept.append(d)
    return kept


def drop_tiny(dets: List[Detection]) -> List[Detection]:
    return [d for d in dets if d.width >= cfg.MIN_BOX_SIDE_PX and d.height >= cfg.MIN_BOX_SIDE_PX]


def assign_ids(dets: List[Detection]) -> List[Detection]:
    """Image-level IDs per category (CAR-01, CAR-02 ...), ordered left-to-right then top-to-bottom."""
    counters: Dict[str, int] = {}
    for d in sorted(dets, key=lambda x: (x.box[0], x.box[1])):
        counters[d.object_type] = counters.get(d.object_type, 0) + 1
        d.det_id = f"{cfg.ID_PREFIX.get(d.object_type, 'OBJ')}-{counters[d.object_type]:02d}"
    return dets


def count_cars(dets: List[Detection]) -> dict:
    """Count cars only (people, buses, trucks, motorcycles are excluded)."""
    cars = [d for d in dets if d.object_type == "car"]
    blue = sum(1 for d in cars if d.colour == "Blue")
    other = len(cars) - blue
    by_colour: Dict[str, int] = {}
    for d in cars:
        by_colour[d.colour or cfg.UNKNOWN_COLOUR] = by_colour.get(d.colour or cfg.UNKNOWN_COLOUR, 0) + 1
    assert len(cars) == blue + other == sum(by_colour.values())
    return {"total": len(cars), "blue": blue, "other": other, "by_colour": by_colour}
