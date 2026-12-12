"""Pedestrian selection and counting (the detection itself is done by the YOLO model)."""
from typing import List

from core.types import Detection

MIN_PED_WIDTH = 5
MIN_PED_HEIGHT = 10


def select_pedestrians(dets: List[Detection], min_conf: float) -> List[Detection]:
    """Keep accepted person detections: confident enough and not degenerate boxes."""
    return [
        d for d in dets
        if d.object_type == "person" and d.confidence >= min_conf
        and d.width >= MIN_PED_WIDTH and d.height >= MIN_PED_HEIGHT
    ]


def count_pedestrians(dets: List[Detection]) -> int:
    return sum(1 for d in dets if d.object_type == "person")
