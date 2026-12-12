import numpy as np

from config import settings as cfg
from core.colour_classifier import classify_car_colour
from tests.helpers import BODY, fake_car_crop


def test_each_supported_colour_is_recognised():
    for name, bgr in BODY.items():
        res = classify_car_colour(fake_car_crop(bgr))
        assert res.name == name, f"{name} was classified as {res.name}"
        assert 0.3 <= res.agreement <= 1.0


def test_windows_do_not_change_body_colour():
    with_glass = classify_car_colour(fake_car_crop(BODY["Blue"], glass=True))
    no_glass = classify_car_colour(fake_car_crop(BODY["Blue"], glass=False))
    assert with_glass.name == no_glass.name == "Blue"


def test_shadow_keeps_hue():
    dark_blue = (110, 35, 10)
    assert classify_car_colour(fake_car_crop(dark_blue)).name == "Blue"


def test_specular_glints_ignored_on_coloured_paint():
    crop = fake_car_crop(BODY["Red"])
    crop[60:75, 60:120] = (255, 255, 255)            # reflection streak
    assert classify_car_colour(crop).name == "Red"


def test_mixed_colours_give_unknown_without_confidence():
    img = np.zeros((120, 200, 3), np.uint8)
    stripes = [BODY["Red"], BODY["Green"], BODY["Blue"], BODY["Yellow"], BODY["White"]]
    for i, c in enumerate(stripes):
        img[:, i * 40:(i + 1) * 40] = c
    res = classify_car_colour(img)
    assert res.name == cfg.UNKNOWN_COLOUR and res.agreement is None


def test_tiny_or_invalid_crops_are_unknown():
    assert classify_car_colour(np.zeros((5, 5, 3), np.uint8)).name == cfg.UNKNOWN_COLOUR
    assert classify_car_colour(None).name == cfg.UNKNOWN_COLOUR
    assert classify_car_colour(np.zeros((50, 50), np.uint8)).name == cfg.UNKNOWN_COLOUR


def test_bgr_order_is_respected():
    """Pure BGR (255,0,0) is blue; if channels were swapped it would be read as red."""
    assert classify_car_colour(fake_car_crop((220, 40, 10))).name == "Blue"
    assert classify_car_colour(fake_car_crop((10, 40, 220))).name == "Red"
