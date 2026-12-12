"""End-to-end LOGIC test of the pipeline using a fake detector.

This verifies counting, colour rules and drawing - it does NOT measure real YOLO accuracy.
"""
import numpy as np

from config import settings as cfg
from core.errors import AppError, DetectionError, ImageLoadError
from core.pipeline import STAGES, AnalysisSettings, analyse_image
from tests.helpers import FakeDetector, make_scene


def test_full_pipeline_counts_colours_and_boxes():
    steps = []
    det = FakeDetector()
    r = analyse_image(make_scene(), AnalysisSettings(), det, "scene.png", lambda i, n, label: steps.append((i, label)))
    assert det.loaded
    assert [s[1] for s in steps] == STAGES and [s[0] for s in steps] == list(range(1, 8))
    a = r.analytics
    assert a["total_cars"] == 3 and a["blue_cars"] == 1 and a["other_colour_cars"] == 2
    assert a["colour_counts"] == {"Blue": 1, "White": 1, "Black": 1}
    assert a["pedestrians"] == 1 and a["vehicle_categories"] == {"car": 3, "truck": 1}
    by_id = {d.det_id: d for d in r.detections}
    assert by_id["CAR-01"].colour == "Blue" and by_id["CAR-01"].rectangle_colour == "RED"
    assert by_id["CAR-02"].rectangle_colour == "BLUE" and by_id["PED-01"].rectangle_colour == "GREEN"
    assert r.annotated_bgr.shape == r.image_bgr.shape and r.processing_time >= 0
    assert tuple(r.annotated_bgr[150, 120]) == cfg.RECT_BGR["RED"]       # bottom edge of the blue car


def test_confidence_threshold_filters_detections():
    r = analyse_image(make_scene(), AnalysisSettings(confidence=0.85), FakeDetector(), "s.png")
    assert r.analytics["total_cars"] == 2 and r.analytics["pedestrians"] == 0


def test_pedestrian_detection_can_be_disabled():
    r = analyse_image(make_scene(), AnalysisSettings(detect_people=False), FakeDetector(), "s.png")
    assert r.analytics["pedestrians"] == 0
    assert all(d.object_type != "person" for d in r.detections)


def test_no_detections_is_handled():
    r = analyse_image(make_scene(), AnalysisSettings(), FakeDetector(dets=[]), "s.png")
    assert r.analytics["total_cars"] == 0 and r.detections == []
    assert np.array_equal(r.annotated_bgr, r.image_bgr)


def test_invalid_input_raises_friendly_error():
    for bad in (None, np.zeros((10, 10), np.uint8), np.zeros((0, 0, 3), np.uint8)):
        try:
            analyse_image(bad, AnalysisSettings(), FakeDetector(), "x")
        except ImageLoadError as exc:
            assert "invalid" in str(exc).lower()
        else:
            raise AssertionError("expected ImageLoadError")


def test_detector_failure_is_wrapped_not_leaked():
    class Broken(FakeDetector):
        def detect(self, *a, **k):
            raise ValueError("secret internal traceback detail")
    try:
        analyse_image(make_scene(), AnalysisSettings(), Broken(), "x")
    except DetectionError as exc:
        assert "secret" not in str(exc) and isinstance(exc, AppError)
    else:
        raise AssertionError("expected DetectionError")


def test_model_load_error_passes_through():
    from core.errors import ModelLoadError

    class NoModel(FakeDetector):
        def ensure_loaded(self):
            raise ModelLoadError("weights missing")
    try:
        analyse_image(make_scene(), AnalysisSettings(), NoModel(), "x")
    except ModelLoadError as exc:
        assert str(exc) == "weights missing"
    else:
        raise AssertionError("expected ModelLoadError")
