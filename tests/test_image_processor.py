import cv2
import numpy as np

from config import settings as cfg
from core.box_rules import assign_rectangle_colour
from core.image_processor import annotate_image
from core.types import Detection


def _prepared(box, obj, colour=None):
    d = Detection(obj, 0.93, box, det_id="CAR-01" if obj == "car" else "PED-01", colour=colour)
    d.rectangle_colour = assign_rectangle_colour(d)
    return d


def test_rectangles_are_drawn_in_mandatory_colours():
    img = np.full((400, 600, 3), 110, np.uint8)
    dets = [_prepared((50, 150, 250, 300), "car", "Blue"),
            _prepared((300, 150, 500, 300), "car", "White"),
            _prepared((520, 150, 580, 300), "person")]
    out = annotate_image(img, dets)
    assert tuple(out[300, 150]) == cfg.RECT_BGR["RED"]      # blue car -> RED
    assert tuple(out[300, 400]) == cfg.RECT_BGR["BLUE"]     # white car -> BLUE
    assert tuple(out[300, 550]) == cfg.RECT_BGR["GREEN"]    # person -> GREEN


def test_original_not_modified_and_resolution_preserved():
    img = np.full((300, 500, 3), 90, np.uint8)
    before = img.copy()
    out = annotate_image(img, [_prepared((50, 100, 200, 250), "car", "Red")])
    assert np.array_equal(img, before)
    assert out.shape == img.shape and not np.array_equal(out, img)


def test_labels_toggle_changes_output():
    img = np.full((300, 500, 3), 90, np.uint8)
    d = [_prepared((50, 100, 200, 250), "car", "Red")]
    with_labels = annotate_image(img, d, show_colour=True, show_conf=True)
    without = annotate_image(img, d, show_colour=False, show_conf=False)
    assert not np.array_equal(with_labels, without)


def test_box_at_image_top_does_not_crash():
    img = np.full((200, 300, 3), 90, np.uint8)
    out = annotate_image(img, [_prepared((10, 0, 120, 100), "car", "Blue")])
    assert out.shape == img.shape


def test_other_vehicles_can_be_hidden():
    img = np.full((300, 500, 3), 90, np.uint8)
    bus = Detection("bus", 0.8, (50, 100, 300, 250), det_id="BUS-01", rectangle_colour="GREY")
    assert not np.array_equal(annotate_image(img, [bus], show_other_vehicles=True), img)
    assert np.array_equal(annotate_image(img, [bus], show_other_vehicles=False), img)
