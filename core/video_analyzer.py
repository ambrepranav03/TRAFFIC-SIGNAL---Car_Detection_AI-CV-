"""Per-frame analysis shared by video files and live cameras."""
import time
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd

from config import settings as cfg
from core.box_rules import assign_rectangle_colour
from core.colour_classifier import classify_car_colour
from core.image_processor import annotate_image
from core.pedestrian_detector import select_pedestrians
from core.pipeline import AnalysisSettings
from core.tracker import IoUTracker
from core.types import Detection
from core.vehicle_counter import drop_tiny, suppress_duplicates


@dataclass
class FrameResult:
    annotated: np.ndarray
    detections: List[Detection]
    cars: int
    blue_cars: int
    other_cars: int
    pedestrians: int
    other_vehicles: int
    inference_time: float


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img
    s = max_side / m
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


class FrameAnalyzer:
    """Detect -> track -> vote colour -> apply rectangle rules -> annotate, frame after frame."""

    def __init__(self, detector, settings: AnalysisSettings, max_side: int = cfg.VIDEO_MAX_SIDE,
                 tracker: Optional[IoUTracker] = None):
        self.detector, self.settings, self.max_side = detector, settings, max_side
        self.tracker = tracker or IoUTracker()
        self.frame_idx = 0

    def process(self, frame_bgr: np.ndarray, source_frame_index: Optional[int] = None) -> FrameResult:
        s = self.settings
        frame = resize_max_side(frame_bgr, self.max_side)
        idx = self.frame_idx if source_frame_index is None else source_frame_index
        self.frame_idx += 1

        t0 = time.perf_counter()
        raw = self.detector.detect(frame, s.confidence, s.imgsz, s.detect_people)
        inf = time.perf_counter() - t0
        raw = [d for d in raw if d.confidence >= s.confidence and (s.detect_people or d.object_type != "person")]
        dets = drop_tiny(suppress_duplicates(raw))
        dets = select_pedestrians(dets, s.confidence) + [d for d in dets if d.object_type != "person"]

        car_colours = {}
        for d in dets:
            if d.object_type == "car":
                x1, y1, x2, y2 = d.box
                car_colours[id(d)] = classify_car_colour(frame[y1:y2, x1:x2])

        shown: List[Detection] = []
        for d, track in self.tracker.update(dets, idx):
            if d.object_type == "car":
                track.votes[car_colours[id(d)].name] += 1
                d.colour = track.colour
            d.det_id = track.display_id
            d.rectangle_colour = assign_rectangle_colour(d)
            shown.append(d)

        annotated = annotate_image(frame, shown, s.show_colour_labels, s.show_conf_labels, s.show_other_vehicles)
        cars = [d for d in shown if d.object_type == "car"]
        blue = sum(1 for d in cars if d.colour == "Blue")
        return FrameResult(
            annotated=annotated, detections=shown, cars=len(cars), blue_cars=blue,
            other_cars=len(cars) - blue,
            pedestrians=sum(1 for d in shown if d.object_type == "person"),
            other_vehicles=sum(1 for d in shown if d.object_type in cfg.OTHER_VEHICLE_TYPES),
            inference_time=inf,
        )

    # ---- cumulative (unique) statistics ----
    def tracks_dataframe(self) -> pd.DataFrame:
        rows = []
        for t in sorted(self.tracker.confirmed_tracks(), key=lambda x: x.display_id):
            rows.append({
                "Track ID": t.display_id, "Object Type": t.object_type.capitalize(),
                "Predicted Colour": t.colour or "",
                "Rectangle Colour": assign_rectangle_colour(_proxy(t)),
                "First Frame": t.first_frame, "Last Frame": t.last_frame, "Frames Seen": t.hits,
                "Mean Confidence (%)": round(t.mean_conf * 100, 1), "Max Confidence (%)": round(t.conf_max * 100, 1),
            })
        return pd.DataFrame(rows, columns=[
            "Track ID", "Object Type", "Predicted Colour", "Rectangle Colour", "First Frame", "Last Frame",
            "Frames Seen", "Mean Confidence (%)", "Max Confidence (%)"])

    def unique_summary(self) -> dict:
        tracks = self.tracker.confirmed_tracks()
        cars = [t for t in tracks if t.object_type == "car"]
        blue = sum(1 for t in cars if t.colour == "Blue")
        colours = {}
        for t in cars:
            colours[t.colour] = colours.get(t.colour, 0) + 1
        ordered = {c: colours[c] for c in cfg.COLOUR_NAMES if c in colours}
        return {
            "unique_cars": len(cars), "unique_blue_cars": blue, "unique_other_colour_cars": len(cars) - blue,
            "unique_pedestrians": sum(1 for t in tracks if t.object_type == "person"),
            "unique_other_vehicles": sum(1 for t in tracks if t.object_type in cfg.OTHER_VEHICLE_TYPES),
            "colour_counts": ordered,
        }


def _proxy(track) -> Detection:
    return Detection(track.object_type, track.mean_conf, track.box, colour=track.colour)
