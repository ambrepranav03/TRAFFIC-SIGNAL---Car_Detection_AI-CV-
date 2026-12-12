"""End-to-end analysis pipeline with genuine progress reporting."""
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from config import settings as cfg
from core import analytics
from core.box_rules import assign_rectangle_colour
from core.colour_classifier import classify_car_colour
from core.errors import AppError, DetectionError, ImageLoadError
from core.image_processor import annotate_image
from core.pedestrian_detector import select_pedestrians
from core.types import Detection
from core.vehicle_counter import assign_ids, drop_tiny, suppress_duplicates
from utils.helpers import now_readable

log = logging.getLogger(__name__)

STAGES = [
    "Loading image",
    "Initializing AI model",
    "Detecting cars and people",
    "Classifying car colours",
    "Drawing bounding boxes",
    "Calculating statistics",
    "Generating final results",
]


@dataclass
class AnalysisSettings:
    confidence: float = cfg.DEFAULT_CONFIDENCE
    imgsz: int = cfg.QUALITY_PRESETS[cfg.DEFAULT_QUALITY]
    detect_people: bool = True
    show_colour_labels: bool = True
    show_conf_labels: bool = True
    show_other_vehicles: bool = True


@dataclass
class AnalysisResult:
    filename: str
    image_bgr: np.ndarray
    annotated_bgr: np.ndarray
    detections: List[Detection]
    analytics: dict
    settings: AnalysisSettings
    model_name: str
    device: str
    processing_time: float
    inference_time: float
    timestamp: str = field(default_factory=now_readable)

    @property
    def run_id(self) -> str:
        return f"{self.filename}|{self.timestamp}"


ProgressCb = Optional[Callable[[int, int, str], None]]


def analyse_image(image_bgr: np.ndarray, settings: AnalysisSettings, detector,
                  filename: str = "uploaded_image", progress: ProgressCb = None) -> AnalysisResult:
    t0 = time.perf_counter()

    def step(i: int) -> None:
        if progress:
            progress(i, len(STAGES), STAGES[i - 1])

    try:
        step(1)
        if (image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3
                or image_bgr.shape[2] != 3 or image_bgr.size == 0):
            raise ImageLoadError("The image data is invalid.")
        h, w = image_bgr.shape[:2]

        step(2)
        detector.ensure_loaded()

        step(3)
        t_inf = time.perf_counter()
        raw = detector.detect(image_bgr, settings.confidence, settings.imgsz, settings.detect_people)
        inference_time = time.perf_counter() - t_inf
        raw = [d for d in raw if d.confidence >= settings.confidence]
        if not settings.detect_people:
            raw = [d for d in raw if d.object_type != "person"]
        dets = drop_tiny(suppress_duplicates(raw))
        dets = select_pedestrians(dets, settings.confidence) + [d for d in dets if d.object_type != "person"]
        assign_ids(dets)

        step(4)
        for d in dets:
            if d.object_type == "car":
                x1, y1, x2, y2 = d.box
                res = classify_car_colour(image_bgr[y1:y2, x1:x2])
                d.colour, d.colour_agreement = res.name, res.agreement
            d.rectangle_colour = assign_rectangle_colour(d)

        step(5)
        annotated = annotate_image(image_bgr, dets, settings.show_colour_labels,
                                   settings.show_conf_labels, settings.show_other_vehicles)

        step(6)
        stats = analytics.compute_analytics(dets, (w, h), settings.detect_people)

        step(7)
        dets.sort(key=lambda d: d.det_id)
        return AnalysisResult(
            filename=filename, image_bgr=image_bgr, annotated_bgr=annotated, detections=dets,
            analytics=stats, settings=settings, model_name=getattr(detector, "model_name", "unknown"),
            device=getattr(detector, "device_label", "CPU"),
            processing_time=time.perf_counter() - t0, inference_time=inference_time,
        )
    except AppError:
        raise
    except MemoryError as exc:
        raise DetectionError("The computer ran out of memory. Try a smaller image or the 'Fast' setting.") from exc
    except Exception as exc:
        log.exception("Unexpected analysis failure")
        raise DetectionError("An unexpected error occurred while analysing the image. Please try another image.") from exc
