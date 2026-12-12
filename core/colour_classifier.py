"""Rule-based car body-colour classification in HSV space (OpenCV).

Pipeline for one detected car crop:
 1. Keep a *body region of interest*: drop the top ~38 % (windows / roof glass), the bottom ~10 %
    (shadow under the car, road) and 10 % of each side (background leaking into the box).
 2. Shrink + median-blur to suppress noise.
 3. Remove specular highlights (blown-out pixels) unless they dominate the region (white car).
 4. Classify every remaining pixel into one of the colour classes with HSV rules.
 5. The most common class wins. If it owns too few pixels the result is 'Other / Unknown'.

Hue is largely unaffected by shadows, so chromatic colours survive lighting changes; the
achromatic classes (white / silver / grey / black) depend on brightness and are the least reliable.
"""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from config import settings as cfg

CLASS_ORDER = [
    "Blue", "Red", "White", "Black", "Silver", "Grey",
    "Green", "Yellow", "Orange", "Brown", cfg.UNKNOWN_COLOUR,
]
_IDX = {name: i for i, name in enumerate(CLASS_ORDER)}

# OpenCV HSV: H 0-179, S 0-255, V 0-255
S_CHROMA_MIN = 60
V_BLACK_MAX = 55
V_GREY_MAX = 125
V_SILVER_MAX = 185


@dataclass
class ColourResult:
    name: str
    agreement: Optional[float]     # share of body pixels with the winning colour; None when Unknown.
    valid_pixels: int              # NOT a calibrated probability - never present it as one.


def _body_roi(crop: np.ndarray) -> np.ndarray:
    h, w = crop.shape[:2]
    y0, y1 = int(h * 0.38), int(h * 0.90)
    x0, x1 = int(w * 0.10), int(w * 0.90)
    if y1 - y0 < 4 or x1 - x0 < 4:
        return crop
    return crop[y0:y1, x0:x1]


def classify_pixels(hsv: np.ndarray) -> np.ndarray:
    """Return an int array of CLASS_ORDER indices, one per pixel."""
    h = hsv[..., 0].astype(np.int32)
    s = hsv[..., 1].astype(np.int32)
    v = hsv[..., 2].astype(np.int32)
    out = np.full(h.shape, _IDX[cfg.UNKNOWN_COLOUR], dtype=np.int32)

    dark = v < V_BLACK_MAX
    chroma = (s >= S_CHROMA_MIN) & ~dark
    achro = ~chroma & ~dark

    out[dark] = _IDX["Black"]
    out[achro & (v < V_GREY_MAX)] = _IDX["Grey"]
    out[achro & (v >= V_GREY_MAX) & (v < V_SILVER_MAX)] = _IDX["Silver"]
    out[achro & (v >= V_SILVER_MAX)] = _IDX["White"]

    out[chroma & ((h <= 7) | (h >= 165))] = _IDX["Red"]
    warm = chroma & (h >= 8) & (h <= 19)
    out[warm & (v >= 140)] = _IDX["Orange"]
    out[warm & (v < 140)] = _IDX["Brown"]
    yellowish = chroma & (h >= 20) & (h <= 35)
    out[yellowish & (v >= 120)] = _IDX["Yellow"]
    out[yellowish & (v < 120)] = _IDX["Brown"]       # dark yellow / olive-brown paint
    out[chroma & (h >= 36) & (h <= 84)] = _IDX["Green"]
    out[chroma & (h >= 90) & (h <= 135)] = _IDX["Blue"]
    # hue 85-89 (teal) and 136-164 (purple / pink) stay 'Other / Unknown'
    return out


def classify_car_colour(crop_bgr: np.ndarray) -> ColourResult:
    """Classify the dominant visible body colour of a car crop (BGR image)."""
    unknown = ColourResult(cfg.UNKNOWN_COLOUR, None, 0)
    if crop_bgr is None or crop_bgr.ndim != 3 or crop_bgr.shape[2] != 3:
        return unknown
    if crop_bgr.shape[0] < 12 or crop_bgr.shape[1] < 12:
        return unknown

    roi = _body_roi(crop_bgr)
    scale = 96.0 / max(roi.shape[:2])
    if scale < 1.0:
        roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    roi = cv2.medianBlur(roi, 3)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    labels = classify_pixels(hsv)
    # Specular highlights: nearly-white glints on coloured paint are not the paint colour.
    glint = (hsv[..., 2] >= 245) & (hsv[..., 1] < 30)
    if glint.mean() < 0.70:                      # if most of the car is "glint" it is a white car
        labels = labels[~glint]
    else:
        labels = labels.reshape(-1)

    if labels.size < cfg.MIN_COLOUR_PIXELS // 4:   # ROI was downscaled, so use a smaller floor
        return unknown
    counts = np.bincount(labels, minlength=len(CLASS_ORDER))
    win = int(counts.argmax())
    share = counts[win] / labels.size
    if share < cfg.MIN_WINNER_SHARE or CLASS_ORDER[win] == cfg.UNKNOWN_COLOUR:
        return ColourResult(cfg.UNKNOWN_COLOUR, None, int(labels.size))
    return ColourResult(CLASS_ORDER[win], float(share), int(labels.size))
