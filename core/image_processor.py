"""Draws bounding boxes and labels onto the image (OpenCV, BGR)."""
from typing import List

import cv2
import numpy as np

from config import settings as cfg
from core.types import Detection


def _label_for(det: Detection, show_colour: bool, show_conf: bool) -> str:
    parts = [det.det_id]
    if det.object_type == "car" and show_colour and det.colour:
        parts.append(det.colour)
    if show_conf:
        parts.append(f"{det.confidence * 100:.0f}%")
    return " ".join(parts)


def annotate_image(
    image_bgr: np.ndarray,
    detections: List[Detection],
    show_colour: bool = True,
    show_conf: bool = True,
    show_other_vehicles: bool = True,
) -> np.ndarray:
    """Return a copy of the image with rectangles + labels. Original resolution is preserved."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    scale = float(np.clip(max(h, w) / 1000.0, 0.6, 3.0))
    thick = max(2, int(round(2 * scale)))
    font, fscale, ftick = cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, max(1, int(round(scale)))

    rank = {"car": 1, "person": 2}      # draw order: other vehicles first, then cars, then people
    for d in sorted(detections, key=lambda x: rank.get(x.object_type, 0)):
        if d.object_type in cfg.OTHER_VEHICLE_TYPES and not show_other_vehicles:
            continue
        colour = cfg.RECT_BGR[d.rectangle_colour or "GREY"]
        x1, y1, x2, y2 = d.box
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thick)

        text = _label_for(d, show_colour, show_conf)
        if d.object_type in cfg.OTHER_VEHICLE_TYPES:
            text = f"{d.object_type.upper()} " + text
        (tw, th), base = cv2.getTextSize(text, font, fscale, ftick)
        pad = max(2, int(2 * scale))
        top = y1 - th - base - 2 * pad
        if top < 0:                                   # no room above: put label inside the box
            top = y1 + thick
        bx2 = min(w - 1, x1 + tw + 2 * pad)
        cv2.rectangle(out, (x1, top), (bx2, top + th + base + 2 * pad), colour, -1)
        txt_col = (255, 255, 255) if d.rectangle_colour in ("RED", "BLUE") else (0, 0, 0)
        cv2.putText(out, text, (x1 + pad, top + th + pad), font, fscale, txt_col, ftick, cv2.LINE_AA)
    return out
