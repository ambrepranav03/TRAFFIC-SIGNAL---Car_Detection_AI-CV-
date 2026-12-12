"""Statistics, confidence monitoring and factual insights computed from real detections."""
from typing import Dict, List

import numpy as np
import pandas as pd

from config import settings as cfg
from core.types import Detection
from core.vehicle_counter import count_cars

RECORD_COLUMNS = [
    "Detection ID", "Object Type", "Predicted Colour", "Detection Confidence (%)",
    "Colour Pixel Agreement (%)", "Bounding Box (x1, y1, x2, y2)", "Rectangle Colour",
]


def detections_to_dataframe(dets: List[Detection]) -> pd.DataFrame:
    rows = [d.as_record() for d in dets]
    return pd.DataFrame(rows, columns=RECORD_COLUMNS)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def compute_analytics(dets: List[Detection], image_size: tuple, people_enabled: bool = True) -> dict:
    cars = [d for d in dets if d.object_type == "car"]
    people = [d for d in dets if d.object_type == "person"]
    others = [d for d in dets if d.object_type in cfg.OTHER_VEHICLE_TYPES]
    counts = count_cars(dets)

    categories: Dict[str, int] = {}
    if cars:
        categories["car"] = len(cars)
    for t in cfg.OTHER_VEHICLE_TYPES:
        n = sum(1 for d in others if d.object_type == t)
        if n:
            categories[t] = n

    colour_counts = {c: counts["by_colour"][c] for c in cfg.COLOUR_NAMES if counts["by_colour"].get(c)}
    colour_pct = {c: round(100.0 * n / counts["total"], 1) for c, n in colour_counts.items()} if counts["total"] else {}

    def stats(items: List[Detection]) -> dict:
        if not items:
            return {"count": 0, "mean": None, "min": None, "max": None}
        v = np.array([d.confidence for d in items]) * 100.0
        return {"count": len(items), "mean": round(float(v.mean()), 1),
                "min": round(float(v.min()), 1), "max": round(float(v.max()), 1)}

    result = {
        "image_width": int(image_size[0]),
        "image_height": int(image_size[1]),
        "total_objects": len(dets),
        "total_vehicles": len(cars) + len(others),
        "total_cars": counts["total"],
        "blue_cars": counts["blue"],
        "other_colour_cars": counts["other"],
        "pedestrians": len(people),
        "pedestrian_detection_enabled": bool(people_enabled),
        "colour_counts": colour_counts,
        "colour_percentages": colour_pct,
        "vehicle_categories": categories,
        "confidence": {"cars": stats(cars), "pedestrians": stats(people), "all_vehicles": stats(cars + others)},
    }
    result["insights"] = build_insights(result)
    return result


def build_insights(a: dict) -> List[str]:
    """Plain factual statements only - no congestion / density claims from a single image."""
    out: List[str] = []
    n = a["total_cars"]
    out.append(f"{_plural(n, 'car')} {'was' if n == 1 else 'were'} detected." if n else "No cars were detected.")
    if n:
        b = a["blue_cars"]
        out.append(f"{_plural(b, 'blue car')} {'was' if b == 1 else 'were'} identified." if b else "No blue cars were identified.")
        out.append(f"{_plural(a['other_colour_cars'], 'car')} had a colour other than blue.")
        top = max(a["colour_counts"].values())
        leaders = [c for c, v in a["colour_counts"].items() if v == top]
        if len(leaders) == 1:
            out.append(f"{leaders[0]} is the most frequently detected car colour ({top} of {n}).")
        else:
            out.append(f"{' and '.join(leaders)} are tied as the most frequent car colours ({top} each).")
        unk = a["colour_counts"].get(cfg.UNKNOWN_COLOUR, 0)
        if unk:
            out.append(f"The colour of {_plural(unk, 'car')} could not be determined reliably.")
    for t, c in a["vehicle_categories"].items():
        if t != "car":
            out.append(f"{_plural(c, t)} detected (not counted as cars).")
    if not a["pedestrian_detection_enabled"]:
        out.append("Pedestrian detection was turned off for this analysis.")
    elif a["pedestrians"]:
        p = a["pedestrians"]
        out.append(f"{_plural(p, 'pedestrian')} {'was' if p == 1 else 'were'} detected.")
    else:
        out.append("No pedestrians were detected.")
    return out
