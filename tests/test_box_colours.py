from core.box_rules import assign_rectangle_colour, rectangle_colour_for_car
from core.types import Detection
from config import settings as cfg


def test_blue_car_gets_red_rectangle():
    assert rectangle_colour_for_car("Blue") == "RED"


def test_every_other_colour_gets_blue_rectangle():
    for c in cfg.COLOUR_NAMES:
        if c != "Blue":
            assert rectangle_colour_for_car(c) == "BLUE", c
    assert rectangle_colour_for_car("") == "BLUE"


def test_person_gets_green_rectangle():
    assert assign_rectangle_colour(Detection("person", 0.9, (0, 0, 20, 40))) == "GREEN"


def test_detection_level_assignment():
    car = Detection("car", 0.9, (0, 0, 50, 50), colour="Blue")
    assert assign_rectangle_colour(car) == "RED"
    car.colour = "White"
    assert assign_rectangle_colour(car) == "BLUE"
    assert assign_rectangle_colour(Detection("bus", 0.9, (0, 0, 50, 50))) == "GREY"


def test_bgr_values_match_rules():
    assert cfg.RECT_BGR["RED"] == (0, 0, 255)      # OpenCV is BGR
    assert cfg.RECT_BGR["BLUE"] == (255, 0, 0)
    assert cfg.RECT_BGR["GREEN"][1] > 100 and cfg.RECT_BGR["GREEN"][0] == cfg.RECT_BGR["GREEN"][2] == 0
